//! Exact SWF geometry primitives: `Twips`, `Fixed16`, `Fixed8`, `Rect`, `RectPx`, and `Matrix2D`.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::ops::{Add, AddAssign, Neg, Sub, SubAssign};

/// Integer coordinate unit in SWF (`1 px = 20 twips`).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
    JsonSchema,
)]
#[serde(transparent)]
pub struct Twips(pub i32);

impl Twips {
    /// Number of twips per logical pixel.
    pub const PER_PIXEL: i32 = 20;
    /// Zero twips.
    pub const ZERO: Self = Self(0);

    /// Creates `Twips` from raw integer value.
    #[inline]
    pub const fn new(raw: i32) -> Self {
        Self(raw)
    }

    /// Returns the raw integer twips count.
    #[inline]
    pub const fn get(self) -> i32 {
        self.0
    }

    /// Converts pixels (`f64`) to nearest integer `Twips`.
    #[inline]
    pub fn from_px_f64(px: f64) -> Self {
        Self((px * f64::from(Self::PER_PIXEL)).round() as i32)
    }

    /// Converts pixels (`f32`) to nearest integer `Twips`.
    #[inline]
    pub fn from_px_f32(px: f32) -> Self {
        Self((px * Self::PER_PIXEL as f32).round() as i32)
    }

    /// Converts `Twips` to exact `f64` pixels.
    #[inline]
    pub fn to_px_f64(self) -> f64 {
        f64::from(self.0) / f64::from(Self::PER_PIXEL)
    }

    /// Converts `Twips` to `f32` pixels.
    #[inline]
    pub fn to_px_f32(self) -> f32 {
        self.0 as f32 / Self::PER_PIXEL as f32
    }
}

impl Add for Twips {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self::Output {
        Self(self.0.saturating_add(rhs.0))
    }
}

impl AddAssign for Twips {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.0 = self.0.saturating_add(rhs.0);
    }
}

impl Sub for Twips {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self::Output {
        Self(self.0.saturating_sub(rhs.0))
    }
}

impl SubAssign for Twips {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.0 = self.0.saturating_sub(rhs.0);
    }
}

impl Neg for Twips {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self::Output {
        Self(self.0.saturating_neg())
    }
}

/// Signed 16.16 fixed-point number (`1.0 == 65536 == 0x0001_0000`).
///
/// Every `i32` value has an exact, lossless IEEE-754 `f64` representation because `65536 = 2^16`
/// and `f64` has 53 bits of significand precision (`> 32` bits).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
    JsonSchema,
)]
#[serde(transparent)]
pub struct Fixed16(pub i32);

impl Fixed16 {
    /// Fixed-point `0.0`.
    pub const ZERO: Self = Self(0);
    /// Fixed-point `1.0` (`65536`).
    pub const ONE: Self = Self(1 << 16);

    /// Creates a `Fixed16` from its raw 16.16 `i32` representation.
    #[inline]
    pub const fn from_raw(raw: i32) -> Self {
        Self(raw)
    }

    /// Returns the raw 16.16 `i32` representation.
    #[inline]
    pub const fn raw(self) -> i32 {
        self.0
    }

    /// Exact lossless conversion to `f64`.
    #[inline]
    pub fn to_f64(self) -> f64 {
        f64::from(self.0) / 65536.0
    }

    /// Lossy conversion to `f32` (for GPU/rasterizer APIs).
    #[inline]
    pub fn to_f32(self) -> f32 {
        self.0 as f32 / 65536.0
    }

    /// Converts an `f64` to `Fixed16` without silent saturation; returns `None` if non-finite or out of `i32` range.
    #[inline]
    pub fn from_f64_lossless(value: f64) -> Option<Self> {
        if !value.is_finite() {
            return None;
        }
        let scaled = (value * 65536.0).round();
        if scaled < f64::from(i32::MIN) || scaled > f64::from(i32::MAX) {
            return None;
        }
        Some(Self(scaled as i32))
    }

    /// Converts an `f64` to `Fixed16`, clamping out-of-range finite values and mapping `NaN` to `0`.
    #[inline]
    pub fn from_f64_clamped(value: f64) -> Self {
        if value.is_nan() {
            return Self::ZERO;
        }
        let scaled = (value * 65536.0)
            .round()
            .clamp(f64::from(i32::MIN), f64::from(i32::MAX));
        Self(scaled as i32)
    }
}

/// Signed 8.8 fixed-point number (`1.0 == 256 == 0x0100`).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
    JsonSchema,
)]
#[serde(transparent)]
pub struct Fixed8(pub i16);

impl Fixed8 {
    pub const ZERO: Self = Self(0);
    pub const ONE: Self = Self(1 << 8);

    #[inline]
    pub const fn from_raw(raw: i16) -> Self {
        Self(raw)
    }

    #[inline]
    pub const fn raw(self) -> i16 {
        self.0
    }

    #[inline]
    pub fn to_f32(self) -> f32 {
        f32::from(self.0) / 256.0
    }

    #[inline]
    pub fn from_f32_clamped(value: f32) -> Self {
        if value.is_nan() {
            return Self::ZERO;
        }
        let scaled = (value * 256.0)
            .round()
            .clamp(f32::from(i16::MIN), f32::from(i16::MAX));
        Self(scaled as i16)
    }
}

/// Axis-aligned bounding box in integer [`Twips`] (maps directly to SWF `RECT`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, JsonSchema)]
pub struct Rect {
    pub x_min: Twips,
    pub x_max: Twips,
    pub y_min: Twips,
    pub y_max: Twips,
}

impl Rect {
    /// Creates a `Rect` from raw twips bounds.
    #[inline]
    pub const fn new(x_min: Twips, x_max: Twips, y_min: Twips, y_max: Twips) -> Self {
        Self {
            x_min,
            x_max,
            y_min,
            y_max,
        }
    }

    /// Creates a `Rect` from origin and dimensions in twips.
    #[inline]
    pub const fn from_xywh(x: Twips, y: Twips, width: Twips, height: Twips) -> Self {
        Self {
            x_min: x,
            x_max: Twips(x.0.saturating_add(width.0)),
            y_min: y,
            y_max: Twips(y.0.saturating_add(height.0)),
        }
    }

    /// Width in twips (`x_max - x_min`).
    #[inline]
    pub const fn width(self) -> Twips {
        Twips(self.x_max.0.saturating_sub(self.x_min.0))
    }

    /// Height in twips (`y_max - y_min`).
    #[inline]
    pub const fn height(self) -> Twips {
        Twips(self.y_max.0.saturating_sub(self.y_min.0))
    }

    /// Returns `true` if width or height is non-positive.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.x_max.0 <= self.x_min.0 || self.y_max.0 <= self.y_min.0
    }

    /// Returns the union bounding box containing both `self` and `other`.
    #[inline]
    pub fn union(self, other: Self) -> Self {
        Self {
            x_min: Twips(self.x_min.0.min(other.x_min.0)),
            x_max: Twips(self.x_max.0.max(other.x_max.0)),
            y_min: Twips(self.y_min.0.min(other.y_min.0)),
            y_max: Twips(self.y_max.0.max(other.y_max.0)),
        }
    }

    /// Converts to pixel-space [`RectPx`].
    #[inline]
    pub fn to_px(self) -> RectPx {
        RectPx::from_rect_twips(self)
    }

    /// Constructs from pixel-space [`RectPx`].
    #[inline]
    pub fn from_px(px: RectPx) -> Self {
        px.to_rect_twips()
    }
}

/// Axis-aligned rectangle in logical pixels (`f32`), used in `Afdec-VG` and render APIs.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
pub struct RectPx {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl RectPx {
    #[inline]
    pub const fn new(x: f32, y: f32, w: f32, h: f32) -> Self {
        Self { x, y, w, h }
    }

    /// Converts to integer [`Rect`] in twips (ordering bounds safely even on negative `w`/`h` or extreme `f32`).
    #[inline]
    pub fn to_rect_twips(self) -> Rect {
        let x0 = Twips::from_px_f64(f64::from(self.x));
        let y0 = Twips::from_px_f64(f64::from(self.y));
        let x1 = Twips::from_px_f64(f64::from(self.x) + f64::from(self.w));
        let y1 = Twips::from_px_f64(f64::from(self.y) + f64::from(self.h));
        Rect {
            x_min: Twips(x0.0.min(x1.0)),
            x_max: Twips(x0.0.max(x1.0)),
            y_min: Twips(y0.0.min(y1.0)),
            y_max: Twips(y0.0.max(y1.0)),
        }
    }

    /// Converts from integer [`Rect`] in twips.
    #[inline]
    pub fn from_rect_twips(rect: Rect) -> Self {
        Self {
            x: rect.x_min.to_px_f32(),
            y: rect.y_min.to_px_f32(),
            w: rect.width().to_px_f32(),
            h: rect.height().to_px_f32(),
        }
    }
}

const fn default_matrix_one() -> f64 {
    1.0
}

/// Floating-point (`f64`) view of a [`Matrix2D`], lossless with respect to all 16.16 fixed-point
/// scale/skew entries and integer twips translations.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Matrix2DFloat {
    #[serde(default = "default_matrix_one")]
    pub a: f64,
    #[serde(default)]
    pub b: f64,
    #[serde(default)]
    pub c: f64,
    #[serde(default = "default_matrix_one")]
    pub d: f64,
    #[serde(default, alias = "tx")]
    pub tx_px: f64,
    #[serde(default, alias = "ty")]
    pub ty_px: f64,
}

impl Default for Matrix2DFloat {
    fn default() -> Self {
        Self {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 1.0,
            tx_px: 0.0,
            ty_px: 0.0,
        }
    }
}

/// Exact 2D affine transformation matrix matching SWF `MATRIX` precision:
/// - `a` (`ScaleX`), `b` (`RotateSkew0`), `c` (`RotateSkew1`), `d` (`ScaleY`) are 16.16 fixed-point;
/// - `tx` (`TranslateX`), `ty` (`TranslateY`) are integer [`Twips`].
///
/// Transforms point `(x, y)` to:
/// - `x' = a * x + c * y + tx`
/// - `y' = b * x + d * y + ty`
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
pub struct Matrix2D {
    /// `ScaleX` (16.16 fixed-point).
    pub a: Fixed16,
    /// `RotateSkew0` (16.16 fixed-point).
    pub b: Fixed16,
    /// `RotateSkew1` (16.16 fixed-point).
    pub c: Fixed16,
    /// `ScaleY` (16.16 fixed-point).
    pub d: Fixed16,
    /// `TranslateX` in twips.
    pub tx: Twips,
    /// `TranslateY` in twips.
    pub ty: Twips,
}

impl Matrix2D {
    /// Identity 2D affine matrix (`a=1, b=0, c=0, d=1, tx=0, ty=0`).
    pub const IDENTITY: Self = Self {
        a: Fixed16::ONE,
        b: Fixed16::ZERO,
        c: Fixed16::ZERO,
        d: Fixed16::ONE,
        tx: Twips::ZERO,
        ty: Twips::ZERO,
    };

    /// Returns `true` if `a != 1.0 || d != 1.0`.
    #[inline]
    pub const fn has_scale(&self) -> bool {
        self.a.0 != Fixed16::ONE.0 || self.d.0 != Fixed16::ONE.0
    }

    /// Returns `true` if `b != 0.0 || c != 0.0`.
    #[inline]
    pub const fn has_rotate(&self) -> bool {
        self.b.0 != 0 || self.c.0 != 0
    }

    /// Returns `true` if `tx != 0 || ty != 0`.
    #[inline]
    pub const fn has_translate(&self) -> bool {
        self.tx.0 != 0 || self.ty.0 != 0
    }

    /// Lossless conversion to [`Matrix2DFloat`].
    #[inline]
    pub fn to_float64(&self) -> Matrix2DFloat {
        Matrix2DFloat {
            a: self.a.to_f64(),
            b: self.b.to_f64(),
            c: self.c.to_f64(),
            d: self.d.to_f64(),
            tx_px: self.tx.to_px_f64(),
            ty_px: self.ty.to_px_f64(),
        }
    }

    /// Lossless conversion from [`Matrix2DFloat`]; returns `None` if any component is non-finite or out of range.
    #[inline]
    pub fn from_float64_lossless(m: Matrix2DFloat) -> Option<Self> {
        let a = Fixed16::from_f64_lossless(m.a)?;
        let b = Fixed16::from_f64_lossless(m.b)?;
        let c = Fixed16::from_f64_lossless(m.c)?;
        let d = Fixed16::from_f64_lossless(m.d)?;
        if !m.tx_px.is_finite() || !m.ty_px.is_finite() {
            return None;
        }
        let tx_scaled = (m.tx_px * f64::from(Twips::PER_PIXEL)).round();
        let ty_scaled = (m.ty_px * f64::from(Twips::PER_PIXEL)).round();
        if tx_scaled < f64::from(i32::MIN)
            || tx_scaled > f64::from(i32::MAX)
            || ty_scaled < f64::from(i32::MIN)
            || ty_scaled > f64::from(i32::MAX)
        {
            return None;
        }
        Some(Self {
            a,
            b,
            c,
            d,
            tx: Twips(tx_scaled as i32),
            ty: Twips(ty_scaled as i32),
        })
    }

    /// Concatenates `self * local` (applying `local` first, then `self`).
    #[inline]
    pub fn concat(&self, local: &Self) -> Self {
        let mul_fixed = |x: i32, y: i32| -> i64 { (i64::from(x) * i64::from(y) + 32768) >> 16 };
        let clamp_i32 = |v: i64| -> i32 { v.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32 };

        let a = clamp_i32(mul_fixed(self.a.0, local.a.0) + mul_fixed(self.c.0, local.b.0));
        let b = clamp_i32(mul_fixed(self.b.0, local.a.0) + mul_fixed(self.d.0, local.b.0));
        let c = clamp_i32(mul_fixed(self.a.0, local.c.0) + mul_fixed(self.c.0, local.d.0));
        let d = clamp_i32(mul_fixed(self.b.0, local.c.0) + mul_fixed(self.d.0, local.d.0));
        let tx = clamp_i32(
            mul_fixed(self.a.0, local.tx.0)
                + mul_fixed(self.c.0, local.ty.0)
                + i64::from(self.tx.0),
        );
        let ty = clamp_i32(
            mul_fixed(self.b.0, local.tx.0)
                + mul_fixed(self.d.0, local.ty.0)
                + i64::from(self.ty.0),
        );

        Self {
            a: Fixed16(a),
            b: Fixed16(b),
            c: Fixed16(c),
            d: Fixed16(d),
            tx: Twips(tx),
            ty: Twips(ty),
        }
    }

    /// Transforms a point in twips by this matrix.
    #[inline]
    pub fn transform_point(&self, x: Twips, y: Twips) -> (Twips, Twips) {
        let mul = |f: i32, v: i32| -> i64 { (i64::from(f) * i64::from(v) + 32768) >> 16 };
        let clamp = |v: i64| -> i32 { v.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32 };
        let nx = clamp(mul(self.a.0, x.0) + mul(self.c.0, y.0) + i64::from(self.tx.0));
        let ny = clamp(mul(self.b.0, x.0) + mul(self.d.0, y.0) + i64::from(self.ty.0));
        (Twips(nx), Twips(ny))
    }
}

impl Default for Matrix2D {
    #[inline]
    fn default() -> Self {
        Self::IDENTITY
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed16_and_matrix_lossless_float_roundtrip() {
        let test_raws = [
            0,
            1,
            -1,
            65536,
            -65536,
            65537,
            -65537,
            0x0100_0001,
            -0x0100_0001,
            i32::MAX,
            i32::MIN,
        ];
        for raw in test_raws {
            let f = Fixed16::from_raw(raw);
            let as_f64 = f.to_f64();
            let back = Fixed16::from_f64_lossless(as_f64).expect("lossless back");
            assert_eq!(back, f, "raw={raw} f64={as_f64}");
        }

        let m = Matrix2D {
            a: Fixed16::from_raw(0x0001_8001),
            b: Fixed16::from_raw(-0x0000_4003),
            c: Fixed16::from_raw(0x0000_7FFF),
            d: Fixed16::from_raw(-0x0002_0001),
            tx: Twips(-12345),
            ty: Twips(67891),
        };
        let flt = m.to_float64();
        let json = serde_json::to_string(&flt).expect("serialize matrix float");
        let flt_back: Matrix2DFloat = serde_json::from_str(&json).expect("deserialize matrix");
        let m_back = Matrix2D::from_float64_lossless(flt_back).expect("lossless matrix back");
        assert_eq!(m_back, m);
    }

    #[test]
    fn matrix_concat_and_transform() {
        let translate = Matrix2D {
            tx: Twips(200),
            ty: Twips(100),
            ..Matrix2D::IDENTITY
        };
        let scale = Matrix2D {
            a: Fixed16::from_raw(2 << 16),
            d: Fixed16::from_raw(3 << 16),
            ..Matrix2D::IDENTITY
        };
        let combined = translate.concat(&scale);
        assert_eq!(
            combined.transform_point(Twips(10), Twips(20)),
            (Twips(220), Twips(160))
        );
    }

    #[test]
    fn rect_twips_and_px_conversion() {
        let r = Rect::from_xywh(Twips(200), Twips(400), Twips(11000), Twips(8000));
        let px = r.to_px();
        assert_eq!(px, RectPx::new(10.0, 20.0, 550.0, 400.0));
        assert_eq!(Rect::from_px(px), r);
    }
}
