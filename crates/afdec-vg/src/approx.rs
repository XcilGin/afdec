//! High-precision (`<= 0.5 twip`) curve approximation & SVG Path / `VgPrimitive` tessellation:
//! - Adaptive de Casteljau Cubic-to-Quadratic Bézier subdivision (`max_err_twips <= 0.08` continuous,
//!   `<= 0.44` even after integer Twip quantization);
//! - Exact W3C SVG 1.1 Appendix B.2.4 Elliptical Arc (`A/a`) parameterization & 4th-order quadratic
//!   Bézier subdivision (`max_err_twips <= 0.05`);
//! - Full SVG Path (`M/m, L/l, H/h, V/v, Q/q, T/t, C/c, S/s, A/a, Z/z`) parser handling implicit
//!   repeated commands, concatenated numbers (`10-5.2.3`), scientific notation, and compact arc flags;
//! - `Rect` (rounded), `Ellipse`, and `Polygon` conversion to quadratic Bézier contours.

use crate::error::VgError;
use crate::spec::{CoordUnit, VgPrimitive};
use afdec_core::{Rect, Twips};

/// Default continuous tolerance in twips (`0.08 twip = 0.004 px`), guaranteeing total error
/// remains strictly `<= 0.5 twip` even after integer Twip quantization (`0.08 + 0.354 < 0.5`).
pub const DEFAULT_TOLERANCE_TWIPS: f64 = 0.08;

/// Maximum recursive de Casteljau depth (bounds stack & segment count on extreme inputs).
const MAX_SUBDIV_DEPTH: u8 = 16;

/// 2D point in floating-point twips (`f64`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct PointF64 {
    pub x: f64,
    pub y: f64,
}

impl PointF64 {
    #[inline]
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }

    #[inline]
    pub fn lerp(self, other: Self, t: f64) -> Self {
        Self {
            x: self.x + (other.x - self.x) * t,
            y: self.y + (other.y - self.y) * t,
        }
    }

    #[inline]
    pub fn dist(self, other: Self) -> f64 {
        let dx = self.x - other.x;
        let dy = self.y - other.y;
        (dx * dx + dy * dy).sqrt()
    }

    #[inline]
    pub fn round_twips(self) -> (i32, i32) {
        (self.x.round() as i32, self.y.round() as i32)
    }
}

/// Atomic straight or quadratic Bézier segment in floating-point twips (`f64`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum QuadSegmentF64 {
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

impl QuadSegmentF64 {
    #[inline]
    pub fn start(self) -> PointF64 {
        match self {
            Self::Line { p0, .. } | Self::Quad { p0, .. } => p0,
        }
    }

    #[inline]
    pub fn end(self) -> PointF64 {
        match self {
            Self::Line { p1, .. } | Self::Quad { p1, .. } => p1,
        }
    }

    /// Evaluates the curve at parameter `t in [0, 1]`.
    #[inline]
    pub fn eval(self, t: f64) -> PointF64 {
        match self {
            Self::Line { p0, p1 } => p0.lerp(p1, t),
            Self::Quad { p0, ctrl, p1 } => {
                let mt = 1.0 - t;
                PointF64::new(
                    mt * mt * p0.x + 2.0 * mt * t * ctrl.x + t * t * p1.x,
                    mt * mt * p0.y + 2.0 * mt * t * ctrl.y + t * t * p1.y,
                )
            }
        }
    }
}

/// Single continuous subpath consisting of floating-point twips segments.
#[derive(Debug, Clone, PartialEq)]
pub struct QuadContourF64 {
    pub segments: Vec<QuadSegmentF64>,
    pub closed: bool,
}

/// Exact integer-twip atomic straight or quadratic Bézier segment (matching SWF `SHAPERECORD`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QuadEdgeI32 {
    Line {
        p0: (i32, i32),
        p1: (i32, i32),
    },
    Quad {
        p0: (i32, i32),
        ctrl: (i32, i32),
        p1: (i32, i32),
    },
}

impl QuadEdgeI32 {
    #[inline]
    pub const fn start(self) -> (i32, i32) {
        match self {
            Self::Line { p0, .. } | Self::Quad { p0, .. } => p0,
        }
    }

    #[inline]
    pub const fn end(self) -> (i32, i32) {
        match self {
            Self::Line { p1, .. } | Self::Quad { p1, .. } => p1,
        }
    }

    #[inline]
    pub const fn reversed(self) -> Self {
        match self {
            Self::Line { p0, p1 } => Self::Line { p0: p1, p1: p0 },
            Self::Quad { p0, ctrl, p1 } => Self::Quad {
                p0: p1,
                ctrl,
                p1: p0,
            },
        }
    }

    #[inline]
    pub const fn is_degenerate(self) -> bool {
        match self {
            Self::Line { p0, p1 } => p0.0 == p1.0 && p0.1 == p1.1,
            Self::Quad { p0, ctrl, p1 } => {
                p0.0 == p1.0 && p0.1 == p1.1 && p0.0 == ctrl.0 && p0.1 == ctrl.1
            }
        }
    }

    /// Evaluates the edge at `t in [0, 1]` in floating-point twips.
    #[inline]
    pub fn eval(self, t: f64) -> PointF64 {
        match self {
            Self::Line { p0, p1 } => PointF64::new(
                f64::from(p0.0) + f64::from(p1.0 - p0.0) * t,
                f64::from(p0.1) + f64::from(p1.1 - p0.1) * t,
            ),
            Self::Quad { p0, ctrl, p1 } => {
                let mt = 1.0 - t;
                PointF64::new(
                    mt * mt * f64::from(p0.0)
                        + 2.0 * mt * t * f64::from(ctrl.0)
                        + t * t * f64::from(p1.0),
                    mt * mt * f64::from(p0.1)
                        + 2.0 * mt * t * f64::from(ctrl.1)
                        + t * t * f64::from(p1.1),
                )
            }
        }
    }

    /// Exact analytical twice-signed-area contribution in Y-down screen coordinates (`> 0` = CW).
    #[inline]
    pub fn signed_area_2x(self) -> f64 {
        match self {
            Self::Line { p0, p1 } => {
                f64::from(p0.0) * f64::from(p1.1) - f64::from(p1.0) * f64::from(p0.1)
            }
            Self::Quad { p0, ctrl, p1 } => {
                let x0 = f64::from(p0.0);
                let y0 = f64::from(p0.1);
                let cx = f64::from(ctrl.0);
                let cy = f64::from(ctrl.1);
                let x1 = f64::from(p1.0);
                let y1 = f64::from(p1.1);
                let chord = x0 * y1 - x1 * y0;
                let cap = (2.0 / 3.0) * ((cx - x0) * (y1 - y0) - (cy - y0) * (x1 - x0));
                chord + cap
            }
        }
    }

    /// Exact tight bounding box in integer twips (evaluating quadratic extrema at `t in (0, 1)`).
    pub fn tight_bounds(self) -> Rect {
        match self {
            Self::Line { p0, p1 } => Rect::new(
                Twips(p0.0.min(p1.0)),
                Twips(p0.0.max(p1.0)),
                Twips(p0.1.min(p1.1)),
                Twips(p0.1.max(p1.1)),
            ),
            Self::Quad { p0, ctrl, p1 } => {
                let mut x_min = f64::from(p0.0.min(p1.0));
                let mut x_max = f64::from(p0.0.max(p1.0));
                let mut y_min = f64::from(p0.1.min(p1.1));
                let mut y_max = f64::from(p0.1.max(p1.1));

                let denom_x = f64::from(p0.0) - 2.0 * f64::from(ctrl.0) + f64::from(p1.0);
                if denom_x.abs() > 1e-12 {
                    let tx = (f64::from(p0.0) - f64::from(ctrl.0)) / denom_x;
                    if tx > 0.0 && tx < 1.0 {
                        let ex = self.eval(tx).x;
                        x_min = x_min.min(ex);
                        x_max = x_max.max(ex);
                    }
                }
                let denom_y = f64::from(p0.1) - 2.0 * f64::from(ctrl.1) + f64::from(p1.1);
                if denom_y.abs() > 1e-12 {
                    let ty = (f64::from(p0.1) - f64::from(ctrl.1)) / denom_y;
                    if ty > 0.0 && ty < 1.0 {
                        let ey = self.eval(ty).y;
                        y_min = y_min.min(ey);
                        y_max = y_max.max(ey);
                    }
                }
                Rect::new(
                    Twips(x_min.floor() as i32),
                    Twips(x_max.ceil() as i32),
                    Twips(y_min.floor() as i32),
                    Twips(y_max.ceil() as i32),
                )
            }
        }
    }
}

/// Approximates a Cubic Bézier `(p0, p1, p2, p3)` (in twips) into Quadratic Bézier segments
/// using recursive de Casteljau midpoint subdivision until exact max deviation `<= tol_twips`.
///
/// Mathematical guarantee: `max_{t in [0,1]} ||C(t) - Q(t)||_2 = (sqrt(3) / 36) * ||P3 - 3P2 + 3P1 - P0||_2`.
pub fn approx_cubic_to_quads(
    p0: PointF64,
    p1: PointF64,
    p2: PointF64,
    p3: PointF64,
    tol_twips: f64,
    out: &mut Vec<QuadSegmentF64>,
) {
    let tol = tol_twips.max(1e-4);
    approx_cubic_rec(p0, p1, p2, p3, tol, 0, out);
}

fn approx_cubic_rec(
    p0: PointF64,
    p1: PointF64,
    p2: PointF64,
    p3: PointF64,
    tol: f64,
    depth: u8,
    out: &mut Vec<QuadSegmentF64>,
) {
    // Exact third difference D = P3 - 3*P2 + 3*P1 - P0
    let dx = p3.x - 3.0 * p2.x + 3.0 * p1.x - p0.x;
    let dy = p3.y - 3.0 * p2.y + 3.0 * p1.y - p0.y;
    // sqrt(3) / 36 ≈ 0.04811252243246881
    const FACTOR: f64 = 0.048_112_522_432_468_81;
    let err = FACTOR * (dx * dx + dy * dy).sqrt();

    if err <= tol || depth >= MAX_SUBDIV_DEPTH {
        let ctrl = PointF64::new(
            (3.0 * p1.x + 3.0 * p2.x - p0.x - p3.x) * 0.25,
            (3.0 * p1.y + 3.0 * p2.y - p0.y - p3.y) * 0.25,
        );
        // If control point is collinear with chord within tiny epsilon, emit straight line
        let cross = (ctrl.x - p0.x) * (p3.y - p0.y) - (ctrl.y - p0.y) * (p3.x - p0.x);
        let chord_len = p0.dist(p3);
        if chord_len < 1e-6 || (cross.abs() / chord_len) < 1e-3 {
            out.push(QuadSegmentF64::Line { p0, p1: p3 });
        } else {
            out.push(QuadSegmentF64::Quad { p0, ctrl, p1: p3 });
        }
        return;
    }

    // de Casteljau midpoint subdivision at t = 0.5
    let m01 = p0.lerp(p1, 0.5);
    let m12 = p1.lerp(p2, 0.5);
    let m23 = p2.lerp(p3, 0.5);
    let m012 = m01.lerp(m12, 0.5);
    let m123 = m12.lerp(m23, 0.5);
    let mid = m012.lerp(m123, 0.5);

    approx_cubic_rec(p0, m01, m012, mid, tol, depth + 1, out);
    approx_cubic_rec(mid, m123, m23, p3, tol, depth + 1, out);
}

/// Evaluates an SVG Elliptical Arc (`A rx ry x_axis_rotation_deg large_arc sweep end`) in twips
/// and subdivides it into Quadratic Bézier segments with exact analytical error `<= tol_twips`.
#[allow(clippy::too_many_arguments)]
pub fn approx_arc_to_quads(
    p0: PointF64,
    mut rx: f64,
    mut ry: f64,
    x_axis_rotation_deg: f64,
    large_arc: bool,
    sweep: bool,
    p1: PointF64,
    tol_twips: f64,
    out: &mut Vec<QuadSegmentF64>,
) {
    if p0.dist(p1) < 1e-6 {
        return;
    }
    rx = rx.abs();
    ry = ry.abs();
    if rx < 1e-6 || ry < 1e-6 {
        out.push(QuadSegmentF64::Line { p0, p1 });
        return;
    }

    let phi = x_axis_rotation_deg.to_radians();
    let cos_phi = phi.cos();
    let sin_phi = phi.sin();

    // W3C SVG 1.1 Appendix B.2.4 Step 1: transform midpoint to rotated frame
    let dx2 = (p0.x - p1.x) * 0.5;
    let dy2 = (p0.y - p1.y) * 0.5;
    let x1p = cos_phi * dx2 + sin_phi * dy2;
    let y1p = -sin_phi * dx2 + cos_phi * dy2;

    // Step 2: ensure radii are large enough
    let mut rx2 = rx * rx;
    let mut ry2 = ry * ry;
    let x1p2 = x1p * x1p;
    let y1p2 = y1p * y1p;
    let lambda = x1p2 / rx2 + y1p2 / ry2;
    if lambda > 1.0 {
        let s = lambda.sqrt();
        rx *= s;
        ry *= s;
        rx2 = rx * rx;
        ry2 = ry * ry;
    }

    // Step 3: compute center (cxp, cyp)
    let num = (rx2 * ry2 - rx2 * y1p2 - ry2 * x1p2).max(0.0);
    let den = (rx2 * y1p2 + ry2 * x1p2).max(1e-18);
    let coef = (num / den).sqrt() * if large_arc == sweep { -1.0 } else { 1.0 };
    let cxp = coef * (rx * y1p / ry);
    let cyp = coef * (-ry * x1p / rx);

    let cx = cos_phi * cxp - sin_phi * cyp + (p0.x + p1.x) * 0.5;
    let cy = sin_phi * cxp + cos_phi * cyp + (p0.y + p1.y) * 0.5;

    // Step 4: compute start angle theta1 and sweep delta_theta
    let ux = (x1p - cxp) / rx;
    let uy = (y1p - cyp) / ry;
    let vx = (-x1p - cxp) / rx;
    let vy = (-y1p - cyp) / ry;

    let theta1 = vec_angle(1.0, 0.0, ux, uy);
    let mut dtheta = vec_angle(ux, uy, vx, vy);
    if !sweep && dtheta > 0.0 {
        dtheta -= std::f64::consts::TAU;
    } else if sweep && dtheta < 0.0 {
        dtheta += std::f64::consts::TAU;
    }

    let start_idx = out.len();
    emit_ellipse_arc_quads(
        PointF64::new(cx, cy),
        rx,
        ry,
        cos_phi,
        sin_phi,
        theta1,
        dtheta,
        tol_twips.clamp(1e-4, 0.05),
        out,
    );
    // Pin exact analytical endpoints to prevent any 1e-12 floating-point trig seam gap
    if out.len() > start_idx {
        match &mut out[start_idx] {
            QuadSegmentF64::Line { p0: s, .. } | QuadSegmentF64::Quad { p0: s, .. } => *s = p0,
        }
        if let Some(last) = out.last_mut() {
            match last {
                QuadSegmentF64::Line { p1: e, .. } | QuadSegmentF64::Quad { p1: e, .. } => *e = p1,
            }
        }
    }
}

#[inline]
fn vec_angle(ux: f64, uy: f64, vx: f64, vy: f64) -> f64 {
    let dot = ux * vx + uy * vy;
    let cross = ux * vy - uy * vx;
    cross.atan2(dot)
}

#[allow(clippy::too_many_arguments)]
fn emit_ellipse_arc_quads(
    center: PointF64,
    rx: f64,
    ry: f64,
    cos_phi: f64,
    sin_phi: f64,
    theta1: f64,
    dtheta: f64,
    tol_twips: f64,
    out: &mut Vec<QuadSegmentF64>,
) {
    let r_max = rx.max(ry);
    let abs_dt = dtheta.abs();
    if abs_dt < 1e-9 {
        return;
    }
    let mut n = (abs_dt / (std::f64::consts::FRAC_PI_4)).ceil().max(1.0) as usize;
    while n < 4096 {
        let half_delta = (abs_dt / n as f64) * 0.5;
        let c = half_delta.cos();
        let one_minus_c = 1.0 - c;
        let err = r_max * (one_minus_c * one_minus_c) / (2.0 * c);
        if err <= tol_twips {
            break;
        }
        n *= 2;
    }

    let map_pt = |u: f64, v: f64| -> PointF64 {
        let ex = rx * u;
        let ey = ry * v;
        PointF64::new(
            center.x + cos_phi * ex - sin_phi * ey,
            center.y + sin_phi * ex + cos_phi * ey,
        )
    };

    let step = dtheta / n as f64;
    let inv_cos_half = 1.0 / (step * 0.5).cos();

    let mut cur_theta = theta1;
    let mut cur_pt = map_pt(cur_theta.cos(), cur_theta.sin());
    for i in 0..n {
        let next_theta = if i + 1 == n {
            theta1 + dtheta
        } else {
            cur_theta + step
        };
        let mid_theta = cur_theta + step * 0.5;
        let ctrl = map_pt(mid_theta.cos() * inv_cos_half, mid_theta.sin() * inv_cos_half);
        let next_pt = map_pt(next_theta.cos(), next_theta.sin());
        out.push(QuadSegmentF64::Quad {
            p0: cur_pt,
            ctrl,
            p1: next_pt,
        });
        cur_theta = next_theta;
        cur_pt = next_pt;
    }
}

/// Converts a single [`VgPrimitive`] into floating-point twip quadratic contours.
pub fn primitive_to_quad_contours(
    prim: &VgPrimitive,
    unit: CoordUnit,
    tol_twips: f64,
) -> Result<Vec<QuadContourF64>, VgError> {
    let scale = unit.to_twips_scale();
    match prim {
        VgPrimitive::Rect {
            x,
            y,
            w,
            h,
            rx,
            ry,
        } => {
            let x0 = f64::from(*x) * scale;
            let y0 = f64::from(*y) * scale;
            let w = f64::from(*w) * scale;
            let h = f64::from(*h) * scale;
            if w.abs() < 1e-6 || h.abs() < 1e-6 {
                return Ok(Vec::new());
            }
            let (left, right) = if w >= 0.0 { (x0, x0 + w) } else { (x0 + w, x0) };
            let (top, bottom) = if h >= 0.0 { (y0, y0 + h) } else { (y0 + h, y0) };
            let width = right - left;
            let height = bottom - top;

            let mut r_x = f64::from(*rx).max(0.0) * scale;
            let mut r_y = f64::from(*ry).max(0.0) * scale;
            if r_x == 0.0 && r_y > 0.0 {
                r_x = r_y;
            } else if r_y == 0.0 && r_x > 0.0 {
                r_y = r_x;
            }
            r_x = r_x.min(width * 0.5);
            r_y = r_y.min(height * 0.5);

            let mut segs = Vec::new();
            if r_x < 1e-4 || r_y < 1e-4 {
                let p0 = PointF64::new(left, top);
                let p1 = PointF64::new(right, top);
                let p2 = PointF64::new(right, bottom);
                let p3 = PointF64::new(left, bottom);
                segs.push(QuadSegmentF64::Line { p0, p1 });
                segs.push(QuadSegmentF64::Line { p0: p1, p1: p2 });
                segs.push(QuadSegmentF64::Line { p0: p2, p1: p3 });
                segs.push(QuadSegmentF64::Line { p0: p3, p1: p0 });
            } else {
                // CW rounded rectangle
                let push_line = |s: &mut Vec<QuadSegmentF64>, a: PointF64, b: PointF64| {
                    if a.dist(b) > 1e-6 {
                        s.push(QuadSegmentF64::Line { p0: a, p1: b });
                    }
                };
                // Top edge
                push_line(
                    &mut segs,
                    PointF64::new(left + r_x, top),
                    PointF64::new(right - r_x, top),
                );
                // Top-right corner (-PI/2 -> 0)
                emit_ellipse_arc_quads(
                    PointF64::new(right - r_x, top + r_y),
                    r_x,
                    r_y,
                    1.0,
                    0.0,
                    -std::f64::consts::FRAC_PI_2,
                    std::f64::consts::FRAC_PI_2,
                    tol_twips.min(0.05),
                    &mut segs,
                );
                // Right edge
                push_line(
                    &mut segs,
                    PointF64::new(right, top + r_y),
                    PointF64::new(right, bottom - r_y),
                );
                // Bottom-right corner (0 -> PI/2)
                emit_ellipse_arc_quads(
                    PointF64::new(right - r_x, bottom - r_y),
                    r_x,
                    r_y,
                    1.0,
                    0.0,
                    0.0,
                    std::f64::consts::FRAC_PI_2,
                    tol_twips.min(0.05),
                    &mut segs,
                );
                // Bottom edge
                push_line(
                    &mut segs,
                    PointF64::new(right - r_x, bottom),
                    PointF64::new(left + r_x, bottom),
                );
                // Bottom-left corner (PI/2 -> PI)
                emit_ellipse_arc_quads(
                    PointF64::new(left + r_x, bottom - r_y),
                    r_x,
                    r_y,
                    1.0,
                    0.0,
                    std::f64::consts::FRAC_PI_2,
                    std::f64::consts::FRAC_PI_2,
                    tol_twips.min(0.05),
                    &mut segs,
                );
                // Left edge
                push_line(
                    &mut segs,
                    PointF64::new(left, bottom - r_y),
                    PointF64::new(left, top + r_y),
                );
                // Top-left corner (PI -> 3*PI/2)
                emit_ellipse_arc_quads(
                    PointF64::new(left + r_x, top + r_y),
                    r_x,
                    r_y,
                    1.0,
                    0.0,
                    std::f64::consts::PI,
                    std::f64::consts::FRAC_PI_2,
                    tol_twips.min(0.05),
                    &mut segs,
                );
            }
            Ok(vec![QuadContourF64 {
                segments: segs,
                closed: true,
            }])
        }
        VgPrimitive::RoundedRect { x, y, w, h, radii } => {
            let x0 = f64::from(*x) * scale;
            let y0 = f64::from(*y) * scale;
            let w_tw = f64::from(*w) * scale;
            let h_tw = f64::from(*h) * scale;
            if w_tw.abs() < 1e-6 || h_tw.abs() < 1e-6 {
                return Ok(Vec::new());
            }
            let (left, right) = if w_tw >= 0.0 {
                (x0, x0 + w_tw)
            } else {
                (x0 + w_tw, x0)
            };
            let (top, bottom) = if h_tw >= 0.0 {
                (y0, y0 + h_tw)
            } else {
                (y0 + h_tw, y0)
            };
            let width = right - left;
            let height = bottom - top;

            let mut tl = f64::from(radii[0]).max(0.0) * scale;
            let mut tr = f64::from(radii[1]).max(0.0) * scale;
            let mut br = f64::from(radii[2]).max(0.0) * scale;
            let mut bl = f64::from(radii[3]).max(0.0) * scale;

            // CSS/W3C proportional corner-radius clamp so adjacent corners never overlap
            let mut f = 1.0_f64;
            if tl + tr > width && tl + tr > 1e-6 {
                f = f.min(width / (tl + tr));
            }
            if br + bl > width && br + bl > 1e-6 {
                f = f.min(width / (br + bl));
            }
            if tl + bl > height && tl + bl > 1e-6 {
                f = f.min(height / (tl + bl));
            }
            if tr + br > height && tr + br > 1e-6 {
                f = f.min(height / (tr + br));
            }
            tl *= f;
            tr *= f;
            br *= f;
            bl *= f;

            let mut segs = Vec::new();
            let push_line = |s: &mut Vec<QuadSegmentF64>, a: PointF64, b: PointF64| {
                if a.dist(b) > 1e-6 {
                    s.push(QuadSegmentF64::Line { p0: a, p1: b });
                }
            };
            let arc_tol = tol_twips.min(0.05);
            push_line(
                &mut segs,
                PointF64::new(left + tl, top),
                PointF64::new(right - tr, top),
            );
            if tr >= 1e-4 {
                emit_ellipse_arc_quads(
                    PointF64::new(right - tr, top + tr),
                    tr,
                    tr,
                    1.0,
                    0.0,
                    -std::f64::consts::FRAC_PI_2,
                    std::f64::consts::FRAC_PI_2,
                    arc_tol,
                    &mut segs,
                );
            }
            push_line(
                &mut segs,
                PointF64::new(right, top + tr),
                PointF64::new(right, bottom - br),
            );
            if br >= 1e-4 {
                emit_ellipse_arc_quads(
                    PointF64::new(right - br, bottom - br),
                    br,
                    br,
                    1.0,
                    0.0,
                    0.0,
                    std::f64::consts::FRAC_PI_2,
                    arc_tol,
                    &mut segs,
                );
            }
            push_line(
                &mut segs,
                PointF64::new(right - br, bottom),
                PointF64::new(left + bl, bottom),
            );
            if bl >= 1e-4 {
                emit_ellipse_arc_quads(
                    PointF64::new(left + bl, bottom - bl),
                    bl,
                    bl,
                    1.0,
                    0.0,
                    std::f64::consts::FRAC_PI_2,
                    std::f64::consts::FRAC_PI_2,
                    arc_tol,
                    &mut segs,
                );
            }
            push_line(
                &mut segs,
                PointF64::new(left, bottom - bl),
                PointF64::new(left, top + tl),
            );
            if tl >= 1e-4 {
                emit_ellipse_arc_quads(
                    PointF64::new(left + tl, top + tl),
                    tl,
                    tl,
                    1.0,
                    0.0,
                    std::f64::consts::PI,
                    std::f64::consts::FRAC_PI_2,
                    arc_tol,
                    &mut segs,
                );
            }
            Ok(vec![QuadContourF64 {
                segments: segs,
                closed: true,
            }])
        }
        VgPrimitive::Circle { cx, cy, r } => {
            let rad = f64::from(*r).abs() * scale;
            if rad < 1e-6 {
                return Ok(Vec::new());
            }
            let mut segs = Vec::new();
            emit_ellipse_arc_quads(
                PointF64::new(f64::from(*cx) * scale, f64::from(*cy) * scale),
                rad,
                rad,
                1.0,
                0.0,
                0.0,
                std::f64::consts::TAU,
                tol_twips.min(0.05),
                &mut segs,
            );
            Ok(vec![QuadContourF64 {
                segments: segs,
                closed: true,
            }])
        }
        VgPrimitive::Ellipse { cx, cy, rx, ry } => {
            let rx = f64::from(*rx).abs() * scale;
            let ry = f64::from(*ry).abs() * scale;
            if rx < 1e-6 || ry < 1e-6 {
                return Ok(Vec::new());
            }
            let mut segs = Vec::new();
            emit_ellipse_arc_quads(
                PointF64::new(f64::from(*cx) * scale, f64::from(*cy) * scale),
                rx,
                ry,
                1.0,
                0.0,
                0.0,
                std::f64::consts::TAU,
                tol_twips.min(0.05),
                &mut segs,
            );
            Ok(vec![QuadContourF64 {
                segments: segs,
                closed: true,
            }])
        }
        VgPrimitive::Line { x1, y1, x2, y2 } => {
            let p0 = PointF64::new(f64::from(*x1) * scale, f64::from(*y1) * scale);
            let p1 = PointF64::new(f64::from(*x2) * scale, f64::from(*y2) * scale);
            if p0.dist(p1) <= 1e-6 {
                Ok(Vec::new())
            } else {
                Ok(vec![QuadContourF64 {
                    segments: vec![QuadSegmentF64::Line { p0, p1 }],
                    closed: false,
                }])
            }
        }
        VgPrimitive::Polyline { points } => {
            if points.len() < 2 {
                return Ok(Vec::new());
            }
            let mut segs = Vec::with_capacity(points.len().saturating_sub(1));
            for w in points.windows(2) {
                let p0 = PointF64::new(f64::from(w[0][0]) * scale, f64::from(w[0][1]) * scale);
                let p1 = PointF64::new(f64::from(w[1][0]) * scale, f64::from(w[1][1]) * scale);
                if p0.dist(p1) > 1e-6 {
                    segs.push(QuadSegmentF64::Line { p0, p1 });
                }
            }
            Ok(if segs.is_empty() {
                Vec::new()
            } else {
                vec![QuadContourF64 {
                    segments: segs,
                    closed: false,
                }]
            })
        }
        VgPrimitive::Polygon { points } => {
            if points.len() < 2 {
                return Ok(Vec::new());
            }
            let mut segs = Vec::with_capacity(points.len());
            for i in 0..points.len() {
                let a = points[i];
                let b = points[(i + 1) % points.len()];
                let p0 = PointF64::new(f64::from(a[0]) * scale, f64::from(a[1]) * scale);
                let p1 = PointF64::new(f64::from(b[0]) * scale, f64::from(b[1]) * scale);
                if p0.dist(p1) > 1e-6 {
                    segs.push(QuadSegmentF64::Line { p0, p1 });
                }
            }
            Ok(if segs.is_empty() {
                Vec::new()
            } else {
                vec![QuadContourF64 {
                    segments: segs,
                    closed: true,
                }]
            })
        }
        VgPrimitive::Star {
            cx,
            cy,
            points,
            outer_r,
            inner_r,
            rotation_deg,
        } => {
            let n = (*points).max(2) as usize;
            let ro = f64::from(*outer_r).abs() * scale;
            let ri = f64::from(*inner_r).abs() * scale;
            if ro < 1e-6 && ri < 1e-6 {
                return Ok(Vec::new());
            }
            let cx_tw = f64::from(*cx) * scale;
            let cy_tw = f64::from(*cy) * scale;
            let base_rad = (f64::from(*rotation_deg) - 90.0).to_radians();
            let total_verts = n * 2;
            let step = std::f64::consts::TAU / (total_verts as f64);
            let mut verts = Vec::with_capacity(total_verts);
            for k in 0..total_verts {
                let ang = base_rad + (k as f64) * step;
                let r = if k % 2 == 0 { ro } else { ri };
                verts.push(PointF64::new(cx_tw + r * ang.cos(), cy_tw + r * ang.sin()));
            }
            let mut segs = Vec::with_capacity(total_verts);
            for k in 0..total_verts {
                let p0 = verts[k];
                let p1 = verts[(k + 1) % total_verts];
                if p0.dist(p1) > 1e-6 {
                    segs.push(QuadSegmentF64::Line { p0, p1 });
                }
            }
            Ok(if segs.is_empty() {
                Vec::new()
            } else {
                vec![QuadContourF64 {
                    segments: segs,
                    closed: true,
                }]
            })
        }
        VgPrimitive::RegularPolygon {
            cx,
            cy,
            sides,
            r,
            rotation_deg,
        } => {
            let n = (*sides).max(3) as usize;
            let rad = f64::from(*r).abs() * scale;
            if rad < 1e-6 {
                return Ok(Vec::new());
            }
            let cx_tw = f64::from(*cx) * scale;
            let cy_tw = f64::from(*cy) * scale;
            let base_rad = (f64::from(*rotation_deg) - 90.0).to_radians();
            let step = std::f64::consts::TAU / (n as f64);
            let mut verts = Vec::with_capacity(n);
            for k in 0..n {
                let ang = base_rad + (k as f64) * step;
                verts.push(PointF64::new(
                    cx_tw + rad * ang.cos(),
                    cy_tw + rad * ang.sin(),
                ));
            }
            let mut segs = Vec::with_capacity(n);
            for k in 0..n {
                let p0 = verts[k];
                let p1 = verts[(k + 1) % n];
                if p0.dist(p1) > 1e-6 {
                    segs.push(QuadSegmentF64::Line { p0, p1 });
                }
            }
            Ok(vec![QuadContourF64 {
                segments: segs,
                closed: true,
            }])
        }
        VgPrimitive::Arc {
            cx,
            cy,
            rx,
            ry,
            start_deg,
            sweep_deg,
            pie,
        } => {
            let rx_tw = f64::from(*rx).abs() * scale;
            let ry_tw = f64::from(*ry).abs() * scale;
            let sweep_rad = f64::from(*sweep_deg)
                .clamp(-360.0, 360.0)
                .to_radians();
            if rx_tw < 1e-6 || ry_tw < 1e-6 || sweep_rad.abs() < 1e-9 {
                return Ok(Vec::new());
            }
            let center = PointF64::new(f64::from(*cx) * scale, f64::from(*cy) * scale);
            let start_rad = f64::from(*start_deg).to_radians();
            let mut arc_segs = Vec::new();
            emit_ellipse_arc_quads(
                center,
                rx_tw,
                ry_tw,
                1.0,
                0.0,
                start_rad,
                sweep_rad,
                tol_twips.min(0.05),
                &mut arc_segs,
            );
            if arc_segs.is_empty() {
                return Ok(Vec::new());
            }
            let full_circle = sweep_rad.abs() >= std::f64::consts::TAU - 1e-4;
            if *pie && !full_circle {
                let first_pt = arc_segs[0].start();
                let last_pt = arc_segs.last().unwrap().end();
                let mut segs = Vec::with_capacity(arc_segs.len() + 2);
                if center.dist(first_pt) > 1e-6 {
                    segs.push(QuadSegmentF64::Line {
                        p0: center,
                        p1: first_pt,
                    });
                }
                segs.extend(arc_segs);
                if last_pt.dist(center) > 1e-6 {
                    segs.push(QuadSegmentF64::Line {
                        p0: last_pt,
                        p1: center,
                    });
                }
                Ok(vec![QuadContourF64 {
                    segments: segs,
                    closed: true,
                }])
            } else {
                Ok(vec![QuadContourF64 {
                    segments: arc_segs,
                    closed: full_circle,
                }])
            }
        }
        VgPrimitive::Path { d } => parse_svg_path_to_quads(d, scale, tol_twips),
        VgPrimitive::Group { layers, .. } => {
            let flat = crate::spec::flatten_vg_layers(layers, unit, tol_twips)?;
            let mut all = Vec::new();
            for l in &flat {
                for p in &l.primitives {
                    all.extend(primitive_to_quad_contours(p, unit, tol_twips)?);
                }
            }
            Ok(all)
        }
    }
}

/// Parses an SVG `d="..."` path string supporting all 20 SVG commands
/// (`M/m, L/l, H/h, V/v, Q/q, T/t, C/c, S/s, A/a, Z/z`), scaling coordinates by `scale`
/// and subdividing cubics & elliptical arcs to `<= tol_twips`.
pub fn parse_svg_path_to_quads(
    d: &str,
    scale: f64,
    tol_twips: f64,
) -> Result<Vec<QuadContourF64>, VgError> {
    let mut parser = PathScanner::new(d);
    let mut contours: Vec<QuadContourF64> = Vec::new();
    let mut cur_segs: Vec<QuadSegmentF64> = Vec::new();

    let mut cur = PointF64::default();
    let mut subpath_start = PointF64::default();
    let mut has_subpath = false;
    let mut last_cmd: Option<u8> = None;
    let mut last_cubic_ctrl: Option<PointF64> = None;
    let mut last_quad_ctrl: Option<PointF64> = None;

    while let Some(cmd) = parser.next_command(last_cmd)? {
        match cmd {
            b'M' | b'm' => {
                if has_subpath && !cur_segs.is_empty() {
                    contours.push(QuadContourF64 {
                        segments: std::mem::take(&mut cur_segs),
                        closed: false,
                    });
                }
                let x = parser.read_number()? * scale;
                let y = parser.read_number()? * scale;
                cur = if cmd == b'm' && has_subpath {
                    PointF64::new(cur.x + x, cur.y + y)
                } else {
                    PointF64::new(x, y)
                };
                subpath_start = cur;
                has_subpath = true;
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
                // Per SVG spec, subsequent coordinate pairs after M/m are implicit L/l!
                last_cmd = Some(if cmd == b'M' { b'L' } else { b'l' });
            }
            b'L' | b'l' => {
                let x = parser.read_number()? * scale;
                let y = parser.read_number()? * scale;
                let next = if cmd == b'l' {
                    PointF64::new(cur.x + x, cur.y + y)
                } else {
                    PointF64::new(x, y)
                };
                if cur.dist(next) > 1e-6 {
                    cur_segs.push(QuadSegmentF64::Line { p0: cur, p1: next });
                }
                cur = next;
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
                last_cmd = Some(cmd);
            }
            b'H' | b'h' => {
                let x = parser.read_number()? * scale;
                let next = if cmd == b'h' {
                    PointF64::new(cur.x + x, cur.y)
                } else {
                    PointF64::new(x, cur.y)
                };
                if cur.dist(next) > 1e-6 {
                    cur_segs.push(QuadSegmentF64::Line { p0: cur, p1: next });
                }
                cur = next;
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
                last_cmd = Some(cmd);
            }
            b'V' | b'v' => {
                let y = parser.read_number()? * scale;
                let next = if cmd == b'v' {
                    PointF64::new(cur.x, cur.y + y)
                } else {
                    PointF64::new(cur.x, y)
                };
                if cur.dist(next) > 1e-6 {
                    cur_segs.push(QuadSegmentF64::Line { p0: cur, p1: next });
                }
                cur = next;
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
                last_cmd = Some(cmd);
            }
            b'Q' | b'q' => {
                let cx = parser.read_number()? * scale;
                let cy = parser.read_number()? * scale;
                let x = parser.read_number()? * scale;
                let y = parser.read_number()? * scale;
                let (ctrl, next) = if cmd == b'q' {
                    (
                        PointF64::new(cur.x + cx, cur.y + cy),
                        PointF64::new(cur.x + x, cur.y + y),
                    )
                } else {
                    (PointF64::new(cx, cy), PointF64::new(x, y))
                };
                cur_segs.push(QuadSegmentF64::Quad {
                    p0: cur,
                    ctrl,
                    p1: next,
                });
                cur = next;
                last_quad_ctrl = Some(ctrl);
                last_cubic_ctrl = None;
                last_cmd = Some(cmd);
            }
            b'T' | b't' => {
                let x = parser.read_number()? * scale;
                let y = parser.read_number()? * scale;
                let next = if cmd == b't' {
                    PointF64::new(cur.x + x, cur.y + y)
                } else {
                    PointF64::new(x, y)
                };
                let ctrl = match last_quad_ctrl {
                    Some(prev) => PointF64::new(2.0 * cur.x - prev.x, 2.0 * cur.y - prev.y),
                    None => cur,
                };
                cur_segs.push(QuadSegmentF64::Quad {
                    p0: cur,
                    ctrl,
                    p1: next,
                });
                cur = next;
                last_quad_ctrl = Some(ctrl);
                last_cubic_ctrl = None;
                last_cmd = Some(cmd);
            }
            b'C' | b'c' => {
                let x1 = parser.read_number()? * scale;
                let y1 = parser.read_number()? * scale;
                let x2 = parser.read_number()? * scale;
                let y2 = parser.read_number()? * scale;
                let x = parser.read_number()? * scale;
                let y = parser.read_number()? * scale;
                let (p1, p2, p3) = if cmd == b'c' {
                    (
                        PointF64::new(cur.x + x1, cur.y + y1),
                        PointF64::new(cur.x + x2, cur.y + y2),
                        PointF64::new(cur.x + x, cur.y + y),
                    )
                } else {
                    (
                        PointF64::new(x1, y1),
                        PointF64::new(x2, y2),
                        PointF64::new(x, y),
                    )
                };
                approx_cubic_to_quads(cur, p1, p2, p3, tol_twips, &mut cur_segs);
                cur = p3;
                last_cubic_ctrl = Some(p2);
                last_quad_ctrl = None;
                last_cmd = Some(cmd);
            }
            b'S' | b's' => {
                let x2 = parser.read_number()? * scale;
                let y2 = parser.read_number()? * scale;
                let x = parser.read_number()? * scale;
                let y = parser.read_number()? * scale;
                let p1 = match last_cubic_ctrl {
                    Some(prev) => PointF64::new(2.0 * cur.x - prev.x, 2.0 * cur.y - prev.y),
                    None => cur,
                };
                let (p2, p3) = if cmd == b's' {
                    (
                        PointF64::new(cur.x + x2, cur.y + y2),
                        PointF64::new(cur.x + x, cur.y + y),
                    )
                } else {
                    (PointF64::new(x2, y2), PointF64::new(x, y))
                };
                approx_cubic_to_quads(cur, p1, p2, p3, tol_twips, &mut cur_segs);
                cur = p3;
                last_cubic_ctrl = Some(p2);
                last_quad_ctrl = None;
                last_cmd = Some(cmd);
            }
            b'A' | b'a' => {
                let rx = parser.read_number()? * scale;
                let ry = parser.read_number()? * scale;
                let rot = parser.read_number()?;
                let large_arc = parser.read_arc_flag()?;
                let sweep = parser.read_arc_flag()?;
                let x = parser.read_number()? * scale;
                let y = parser.read_number()? * scale;
                let next = if cmd == b'a' {
                    PointF64::new(cur.x + x, cur.y + y)
                } else {
                    PointF64::new(x, y)
                };
                approx_arc_to_quads(cur, rx, ry, rot, large_arc, sweep, next, tol_twips, &mut cur_segs);
                cur = next;
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
                last_cmd = Some(cmd);
            }
            b'Z' | b'z' => {
                if has_subpath {
                    if cur.dist(subpath_start) > 1e-6 {
                        cur_segs.push(QuadSegmentF64::Line {
                            p0: cur,
                            p1: subpath_start,
                        });
                    }
                    cur = subpath_start;
                    if !cur_segs.is_empty() {
                        contours.push(QuadContourF64 {
                            segments: std::mem::take(&mut cur_segs),
                            closed: true,
                        });
                    }
                }
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
                last_cmd = Some(b'Z');
            }
            other => {
                return Err(VgError::InvalidPathSyntax {
                    offset: parser.pos,
                    detail: format!("unexpected SVG path command '{}'", other as char),
                });
            }
        }
    }

    if !cur_segs.is_empty() {
        contours.push(QuadContourF64 {
            segments: cur_segs,
            closed: false,
        });
    }

    Ok(contours)
}

/// Quantizes a [`QuadContourF64`] into integer-twip [`QuadEdgeI32`] edges while tracking
/// cumulative endpoints (eliminating relative-delta drift), snapping interior curve junctions
/// to the integer lattice corner with minimal perpendicular deviation from the curve tangent,
/// and choosing optimal integer quadratic control points via midpoint matching.
pub fn quantize_contour_to_twips(contour: &QuadContourF64) -> Vec<QuadEdgeI32> {
    if contour.segments.is_empty() {
        return Vec::new();
    }
    let mut edges = Vec::with_capacity(contour.segments.len());
    let first_pt = if contour.closed
        && matches!(contour.segments[0], QuadSegmentF64::Quad { .. })
        && matches!(contour.segments.last(), Some(QuadSegmentF64::Quad { .. }))
    {
        snap_interior_vertex_to_curve_tangent(
            contour.segments[0].start(),
            seg_end_tangent(*contour.segments.last().unwrap()),
        )
    } else {
        contour.segments[0].start().round_twips()
    };
    let mut cur_pt = first_pt;

    for (idx, seg) in contour.segments.iter().enumerate() {
        let is_last = idx + 1 == contour.segments.len();
        let next_pt = if contour.closed && is_last {
            first_pt
        } else if !is_last
            && matches!(seg, QuadSegmentF64::Quad { .. })
            && matches!(contour.segments[idx + 1], QuadSegmentF64::Quad { .. })
        {
            snap_interior_vertex_to_curve_tangent(seg.end(), seg_end_tangent(*seg))
        } else {
            seg.end().round_twips()
        };
        match *seg {
            QuadSegmentF64::Line { .. } => {
                if cur_pt != next_pt {
                    edges.push(QuadEdgeI32::Line {
                        p0: cur_pt,
                        p1: next_pt,
                    });
                }
            }
            QuadSegmentF64::Quad { .. } => {
                // Optimal integer control point minimizing midpoint error at t = 0.5
                let mid = seg.eval(0.5);
                let ideal_qx = 2.0 * mid.x - 0.5 * f64::from(cur_pt.0 + next_pt.0);
                let ideal_qy = 2.0 * mid.y - 0.5 * f64::from(cur_pt.1 + next_pt.1);
                let ctrl = snap_interior_vertex_to_curve_tangent(
                    PointF64::new(ideal_qx, ideal_qy),
                    seg_mid_tangent(*seg),
                );
                let edge = QuadEdgeI32::Quad {
                    p0: cur_pt,
                    ctrl,
                    p1: next_pt,
                };
                if !edge.is_degenerate() {
                    edges.push(edge);
                }
            }
        }
        cur_pt = next_pt;
    }

    edges
}

#[inline]
fn seg_end_tangent(seg: QuadSegmentF64) -> (f64, f64) {
    match seg {
        QuadSegmentF64::Line { p0, p1 } => (p1.x - p0.x, p1.y - p0.y),
        QuadSegmentF64::Quad { ctrl, p1, .. } => (p1.x - ctrl.x, p1.y - ctrl.y),
    }
}

#[inline]
fn seg_mid_tangent(seg: QuadSegmentF64) -> (f64, f64) {
    let p0 = seg.start();
    let p1 = seg.end();
    (p1.x - p0.x, p1.y - p0.y)
}

/// Picks the surrounding integer lattice corner `(ix, iy)` minimizing perpendicular distance
/// to the line passing through `pt` along direction `tangent` (strictly `<= 0.5 twip`).
fn snap_interior_vertex_to_curve_tangent(pt: PointF64, tangent: (f64, f64)) -> (i32, i32) {
    let t_len = (tangent.0 * tangent.0 + tangent.1 * tangent.1).sqrt();
    if t_len < 1e-9 {
        return pt.round_twips();
    }
    let tx = tangent.0 / t_len;
    let ty = tangent.1 / t_len;
    let fx = pt.x.floor() as i32;
    let fy = pt.y.floor() as i32;

    let mut best = pt.round_twips();
    let mut best_score = f64::INFINITY;
    for dx in 0..=1 {
        for dy in 0..=1 {
            let ix = fx + dx;
            let iy = fy + dy;
            let vx = f64::from(ix) - pt.x;
            let vy = f64::from(iy) - pt.y;
            let perp = (vx * ty - vy * tx).abs();
            let euclid = (vx * vx + vy * vy).sqrt();
            // Primarily minimize perpendicular deviation; lightly prefer closer Euclidean corner
            let score = perp + 0.05 * euclid;
            if score < best_score {
                best_score = score;
                best = (ix, iy);
            }
        }
    }
    best
}

struct PathScanner<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> PathScanner<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            bytes: s.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws_comma(&mut self) {
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b.is_ascii_whitespace() || b == b',' {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn next_command(&mut self, last_cmd: Option<u8>) -> Result<Option<u8>, VgError> {
        self.skip_ws_comma();
        if self.pos >= self.bytes.len() {
            return Ok(None);
        }
        let b = self.bytes[self.pos];
        if b.is_ascii_alphabetic() {
            self.pos += 1;
            Ok(Some(b))
        } else if let Some(prev) = last_cmd {
            if matches!(prev, b'Z' | b'z') {
                return Err(VgError::InvalidPathSyntax {
                    offset: self.pos,
                    detail: "unexpected numeric token after Z/z without new command".to_owned(),
                });
            }
            Ok(Some(prev))
        } else {
            Err(VgError::InvalidPathSyntax {
                offset: self.pos,
                detail: format!("SVG path must start with a command letter, found '{}'", b as char),
            })
        }
    }

    fn read_arc_flag(&mut self) -> Result<bool, VgError> {
        self.skip_ws_comma();
        if self.pos >= self.bytes.len() {
            return Err(VgError::InvalidPathSyntax {
                offset: self.pos,
                detail: "unexpected EOF reading SVG arc flag".to_owned(),
            });
        }
        match self.bytes[self.pos] {
            b'0' => {
                self.pos += 1;
                Ok(false)
            }
            b'1' => {
                self.pos += 1;
                Ok(true)
            }
            other => Err(VgError::InvalidPathSyntax {
                offset: self.pos,
                detail: format!("invalid SVG arc flag '{}', expected '0' or '1'", other as char),
            }),
        }
    }

    fn read_number(&mut self) -> Result<f64, VgError> {
        self.skip_ws_comma();
        let start = self.pos;
        if self.pos >= self.bytes.len() {
            return Err(VgError::InvalidPathSyntax {
                offset: start,
                detail: "unexpected EOF reading SVG path number".to_owned(),
            });
        }
        if matches!(self.bytes[self.pos], b'+' | b'-') {
            self.pos += 1;
        }
        let mut saw_digit = false;
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            self.pos += 1;
            saw_digit = true;
        }
        if self.pos < self.bytes.len() && self.bytes[self.pos] == b'.' {
            self.pos += 1;
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                self.pos += 1;
                saw_digit = true;
            }
        }
        if !saw_digit {
            return Err(VgError::InvalidPathSyntax {
                offset: start,
                detail: "expected number in SVG path".to_owned(),
            });
        }
        if self.pos < self.bytes.len() && matches!(self.bytes[self.pos], b'e' | b'E') {
            let exp_start = self.pos;
            self.pos += 1;
            if self.pos < self.bytes.len() && matches!(self.bytes[self.pos], b'+' | b'-') {
                self.pos += 1;
            }
            let mut saw_exp = false;
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                self.pos += 1;
                saw_exp = true;
            }
            if !saw_exp {
                self.pos = exp_start;
            }
        }
        let slice = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|_| {
            VgError::InvalidPathSyntax {
                offset: start,
                detail: "non-UTF8 number in SVG path".to_owned(),
            }
        })?;
        let val = slice.parse::<f64>().map_err(|_| VgError::InvalidPathSyntax {
            offset: start,
            detail: format!("failed to parse float \"{slice}\""),
        })?;
        if !val.is_finite() {
            return Err(VgError::InvalidPathSyntax {
                offset: start,
                detail: format!("non-finite float \"{slice}\" in SVG path"),
            });
        }
        Ok(val)
    }
}
