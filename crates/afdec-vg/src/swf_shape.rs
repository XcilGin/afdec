//! Exact MSB-first SWF bitstream codec for `DefineShape1..4` (`SHAPEWITHSTYLE`),
//! `DefineFont`/`DefineFont2`/`DefineFont3` glyph outlines (plain `SHAPE`), and
//! `DefineMorphShape1..2` (`MORPHFILLSTYLEARRAY`, `MORPHLINESTYLEARRAY`, `StartEdges`, `EndEdges`).

use crate::error::VgError;
use afdec_core::{CharacterId, Fixed16, Fixed8, Matrix2D, Rgba, Twips};
use afdec_swf::tag::ShapeVersion;
use afdec_swf::{min_signed_bits, min_unsigned_bits, BitReader, BitWriter};

/// Maximum signed delta representable in SWF `StraightEdgeRecord` / `CurvedEdgeRecord` (`SB[17]`).
const MAX_EDGE_DELTA: i32 = 65_535;
const MIN_EDGE_DELTA: i32 = -65_536;

/// SWF gradient spread mode (`UB[2]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SwfSpreadMode {
    #[default]
    Pad,
    Reflect,
    Repeat,
}

impl SwfSpreadMode {
    #[inline]
    pub const fn from_u8(v: u8) -> Self {
        match v & 0x03 {
            1 => Self::Reflect,
            2 => Self::Repeat,
            _ => Self::Pad,
        }
    }

    #[inline]
    pub const fn to_u8(self) -> u8 {
        match self {
            Self::Pad => 0,
            Self::Reflect => 1,
            Self::Repeat => 2,
        }
    }
}

/// SWF gradient interpolation color space (`UB[2]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SwfInterpolationMode {
    #[default]
    NormalRgb,
    LinearRgb,
}

impl SwfInterpolationMode {
    #[inline]
    pub const fn from_u8(v: u8) -> Self {
        if (v & 0x03) == 1 {
            Self::LinearRgb
        } else {
            Self::NormalRgb
        }
    }

    #[inline]
    pub const fn to_u8(self) -> u8 {
        match self {
            Self::NormalRgb => 0,
            Self::LinearRgb => 1,
        }
    }
}

/// Single SWF `GRADRECORD` (`Ratio: UI8`, `Color: RGB|RGBA`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SwfGradientStop {
    pub ratio: u8,
    pub color: Rgba,
}

/// Complete SWF `FILLSTYLE` supporting Solid, Linear/Radial/Focal Gradient, and Bitmap fills.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum SwfFillStyle {
    Solid(Rgba),
    LinearGradient {
        matrix: Matrix2D,
        spread: SwfSpreadMode,
        interpolation: SwfInterpolationMode,
        stops: Vec<SwfGradientStop>,
    },
    RadialGradient {
        matrix: Matrix2D,
        spread: SwfSpreadMode,
        interpolation: SwfInterpolationMode,
        stops: Vec<SwfGradientStop>,
    },
    FocalGradient {
        matrix: Matrix2D,
        spread: SwfSpreadMode,
        interpolation: SwfInterpolationMode,
        stops: Vec<SwfGradientStop>,
        focal_point: Fixed8,
    },
    Bitmap {
        bitmap_id: CharacterId,
        matrix: Matrix2D,
        repeat: bool,
        smoothed: bool,
    },
}

/// SWF `LINESTYLE2` cap style (`UB[2]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SwfLineCap {
    #[default]
    Round,
    Butt,
    Square,
}

impl SwfLineCap {
    #[inline]
    pub const fn from_u8(v: u8) -> Self {
        match v & 0x03 {
            1 => Self::Butt,
            2 => Self::Square,
            _ => Self::Round,
        }
    }

    #[inline]
    pub const fn to_u8(self) -> u8 {
        match self {
            Self::Round => 0,
            Self::Butt => 1,
            Self::Square => 2,
        }
    }
}

/// SWF `LINESTYLE2` join style (`UB[2]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SwfLineJoin {
    #[default]
    Round,
    Bevel,
    Miter,
}

impl SwfLineJoin {
    #[inline]
    pub const fn from_u8(v: u8) -> Self {
        match v & 0x03 {
            1 => Self::Bevel,
            2 => Self::Miter,
            _ => Self::Round,
        }
    }

    #[inline]
    pub const fn to_u8(self) -> u8 {
        match self {
            Self::Round => 0,
            Self::Bevel => 1,
            Self::Miter => 2,
        }
    }
}

/// Unified SWF `LINESTYLE` (V1..V3) and `LINESTYLE2` (V4) stroke definition.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SwfLineStyle {
    /// Stroke width in twips (`0` = 1px device hairline).
    pub width: u16,
    pub start_cap: SwfLineCap,
    pub end_cap: SwfLineCap,
    pub join: SwfLineJoin,
    /// Unsigned 8.8 fixed-point miter limit factor (`0x0300` == `3.0`).
    pub miter_limit: u16,
    pub no_hscale: bool,
    pub no_vscale: bool,
    pub pixel_hinting: bool,
    pub no_close: bool,
    /// `true` if `LINESTYLE2` used `HasFillFlag` (gradient/bitmap or filled stroke).
    pub has_fill_flag: bool,
    pub fill: SwfFillStyle,
}

impl SwfLineStyle {
    /// Constructs a simple solid-color stroke with default round cap/join.
    pub fn solid(width_twips: u16, color: Rgba) -> Self {
        Self {
            width: width_twips,
            start_cap: SwfLineCap::Round,
            end_cap: SwfLineCap::Round,
            join: SwfLineJoin::Round,
            miter_limit: 0x0300,
            no_hscale: false,
            no_vscale: false,
            pixel_hinting: false,
            no_close: false,
            has_fill_flag: false,
            fill: SwfFillStyle::Solid(color),
        }
    }
}

/// SWF `StyleChangeRecord` (`TypeFlag == 0`, non-zero state flags).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct StyleChangeRecord {
    /// Absolute target pen position `(MoveDeltaX, MoveDeltaY)` in twips relative to shape `(0, 0)`.
    pub move_to: Option<(i32, i32)>,
    pub fill_style_0: Option<u32>,
    pub fill_style_1: Option<u32>,
    pub line_style: Option<u32>,
    pub new_styles: Option<(Vec<SwfFillStyle>, Vec<SwfLineStyle>)>,
}

/// Single SWF `SHAPERECORD` item (excluding the implicit terminal `EndShapeRecord`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShapeRecord {
    StyleChange(StyleChangeRecord),
    StraightEdge {
        dx: i32,
        dy: i32,
    },
    CurvedEdge {
        control_dx: i32,
        control_dy: i32,
        anchor_dx: i32,
        anchor_dy: i32,
    },
}

/// Decoded `SHAPEWITHSTYLE` payload of `DefineShape(1..=4)`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SwfShapeWithStyle {
    pub fill_styles: Vec<SwfFillStyle>,
    pub line_styles: Vec<SwfLineStyle>,
    pub records: Vec<ShapeRecord>,
}

/// Decoded plain `SHAPE` payload (used by `DefineFont*` glyphs and `DefineMorphShape*` edges).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SwfShape {
    pub records: Vec<ShapeRecord>,
}

/// Paired start/end gradient stop inside `MORPHGRADIENT`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MorphGradientStop {
    pub start_ratio: u8,
    pub start_color: Rgba,
    pub end_ratio: u8,
    pub end_color: Rgba,
}

/// Paired start/end `MORPHFILLSTYLE`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum MorphFillStyle {
    Solid {
        start_color: Rgba,
        end_color: Rgba,
    },
    LinearGradient {
        start_matrix: Matrix2D,
        end_matrix: Matrix2D,
        spread: SwfSpreadMode,
        interpolation: SwfInterpolationMode,
        stops: Vec<MorphGradientStop>,
    },
    RadialGradient {
        start_matrix: Matrix2D,
        end_matrix: Matrix2D,
        spread: SwfSpreadMode,
        interpolation: SwfInterpolationMode,
        stops: Vec<MorphGradientStop>,
    },
    FocalGradient {
        start_matrix: Matrix2D,
        end_matrix: Matrix2D,
        spread: SwfSpreadMode,
        interpolation: SwfInterpolationMode,
        stops: Vec<MorphGradientStop>,
        start_focal_point: Fixed8,
        end_focal_point: Fixed8,
    },
    Bitmap {
        bitmap_id: CharacterId,
        start_matrix: Matrix2D,
        end_matrix: Matrix2D,
        repeat: bool,
        smoothed: bool,
    },
}

/// Paired start/end `MORPHLINESTYLE` / `MORPHLINESTYLE2`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct MorphLineStyle {
    pub start_width: u16,
    pub end_width: u16,
    pub start_cap: SwfLineCap,
    pub end_cap: SwfLineCap,
    pub join: SwfLineJoin,
    pub miter_limit: u16,
    pub no_hscale: bool,
    pub no_vscale: bool,
    pub pixel_hinting: bool,
    pub no_close: bool,
    pub has_fill_flag: bool,
    pub fill: MorphFillStyle,
}

/// Decoded `DefineMorphShape` / `DefineMorphShape2` payload (`MorphFillStyles`..`EndEdges`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SwfMorphShapeData {
    pub fill_styles: Vec<MorphFillStyle>,
    pub line_styles: Vec<MorphLineStyle>,
    pub start_edges: Vec<ShapeRecord>,
    pub end_edges: Vec<ShapeRecord>,
}

// ============================================================================
// Decode: DefineShape1..4 & Plain SHAPE
// ============================================================================

/// Decodes a `DefineShape(1..=4)` `SHAPEWITHSTYLE` byte slice.
pub fn decode_shape_with_style(
    bytes: &[u8],
    version: ShapeVersion,
) -> Result<SwfShapeWithStyle, VgError> {
    let mut r = BitReader::new(bytes, 0);
    let shape_ver = version.version_num();
    let fill_styles = read_fill_style_array(&mut r, shape_ver)?;
    let line_styles = read_line_style_array(&mut r, shape_ver)?;
    let records = read_shape_records(&mut r, Some(shape_ver))?;
    Ok(SwfShapeWithStyle {
        fill_styles,
        line_styles,
        records,
    })
}

/// Decodes a plain `SHAPE` byte slice (e.g. a single `DefineFont*` glyph or morph edge stream).
pub fn decode_plain_shape(bytes: &[u8]) -> Result<SwfShape, VgError> {
    let mut r = BitReader::new(bytes, 0);
    let records = read_shape_records(&mut r, None)?;
    Ok(SwfShape { records })
}

fn read_style_count(r: &mut BitReader<'_>, shape_ver: u8) -> Result<usize, VgError> {
    let first = r.read_u8()?;
    if first == 0xFF && shape_ver >= 2 {
        Ok(usize::from(r.read_u16()?))
    } else {
        Ok(usize::from(first))
    }
}

fn read_fill_style_array(
    r: &mut BitReader<'_>,
    shape_ver: u8,
) -> Result<Vec<SwfFillStyle>, VgError> {
    let count = read_style_count(r, shape_ver)?;
    let mut out = Vec::with_capacity(count.min(4096));
    for _ in 0..count {
        out.push(read_fill_style(r, shape_ver)?);
    }
    Ok(out)
}

fn read_fill_style(r: &mut BitReader<'_>, shape_ver: u8) -> Result<SwfFillStyle, VgError> {
    let fill_type = r.read_u8()?;
    let has_alpha = shape_ver >= 3;
    match fill_type {
        0x00 => {
            let color = if has_alpha {
                r.read_rgba()?
            } else {
                r.read_rgb()?.with_alpha(255)
            };
            Ok(SwfFillStyle::Solid(color))
        }
        0x10 | 0x12 | 0x13 => {
            let matrix = r.read_matrix()?;
            let grad_hdr = r.read_u8()?;
            let spread = SwfSpreadMode::from_u8(grad_hdr >> 6);
            let interpolation = SwfInterpolationMode::from_u8((grad_hdr >> 4) & 0x03);
            let num_grads = usize::from(grad_hdr & 0x0F);
            let mut stops = Vec::with_capacity(num_grads);
            for _ in 0..num_grads {
                let ratio = r.read_u8()?;
                let color = if has_alpha {
                    r.read_rgba()?
                } else {
                    r.read_rgb()?.with_alpha(255)
                };
                stops.push(SwfGradientStop { ratio, color });
            }
            match fill_type {
                0x10 => Ok(SwfFillStyle::LinearGradient {
                    matrix,
                    spread,
                    interpolation,
                    stops,
                }),
                0x12 => Ok(SwfFillStyle::RadialGradient {
                    matrix,
                    spread,
                    interpolation,
                    stops,
                }),
                _ => {
                    let focal_point = Fixed8::from_raw(r.read_i16()?);
                    Ok(SwfFillStyle::FocalGradient {
                        matrix,
                        spread,
                        interpolation,
                        stops,
                        focal_point,
                    })
                }
            }
        }
        0x40..=0x43 => {
            let bitmap_id = CharacterId(r.read_u16()?);
            let matrix = r.read_matrix()?;
            let repeat = matches!(fill_type, 0x40 | 0x42);
            let smoothed = matches!(fill_type, 0x40 | 0x41);
            Ok(SwfFillStyle::Bitmap {
                bitmap_id,
                matrix,
                repeat,
                smoothed,
            })
        }
        other => Err(VgError::BitstreamCorrupt {
            byte_offset: r.abs_pos(),
            detail: format!("unknown SWF FillStyleType 0x{other:02X}"),
        }),
    }
}

fn read_line_style_array(
    r: &mut BitReader<'_>,
    shape_ver: u8,
) -> Result<Vec<SwfLineStyle>, VgError> {
    let count = read_style_count(r, shape_ver)?;
    let mut out = Vec::with_capacity(count.min(4096));
    for _ in 0..count {
        out.push(read_line_style(r, shape_ver)?);
    }
    Ok(out)
}

fn read_line_style(r: &mut BitReader<'_>, shape_ver: u8) -> Result<SwfLineStyle, VgError> {
    let width = r.read_u16()?;
    if shape_ver < 4 {
        let color = if shape_ver >= 3 {
            r.read_rgba()?
        } else {
            r.read_rgb()?.with_alpha(255)
        };
        return Ok(SwfLineStyle::solid(width, color));
    }

    // LINESTYLE2 (DefineShape4): 16-bit MSB-first flags
    let start_cap = SwfLineCap::from_u8(r.read_ub(2)? as u8);
    let join = SwfLineJoin::from_u8(r.read_ub(2)? as u8);
    let has_fill_flag = r.read_bit()?;
    let no_hscale = r.read_bit()?;
    let no_vscale = r.read_bit()?;
    let pixel_hinting = r.read_bit()?;
    let _reserved = r.read_ub(5)?;
    let no_close = r.read_bit()?;
    let end_cap = SwfLineCap::from_u8(r.read_ub(2)? as u8);

    let miter_limit = if join == SwfLineJoin::Miter {
        r.read_u16()?
    } else {
        0x0300
    };

    let fill = if has_fill_flag {
        read_fill_style(r, 4)?
    } else {
        SwfFillStyle::Solid(r.read_rgba()?)
    };

    Ok(SwfLineStyle {
        width,
        start_cap,
        end_cap,
        join,
        miter_limit,
        no_hscale,
        no_vscale,
        pixel_hinting,
        no_close,
        has_fill_flag,
        fill,
    })
}

fn read_shape_records(
    r: &mut BitReader<'_>,
    style_shape_ver: Option<u8>,
) -> Result<Vec<ShapeRecord>, VgError> {
    r.align_byte();
    if r.is_eof() {
        return Ok(Vec::new());
    }
    let mut num_fill_bits = r.read_ub(4)? as u8;
    let mut num_line_bits = r.read_ub(4)? as u8;
    let mut records = Vec::new();

    loop {
        if r.is_eof() {
            break;
        }
        let is_edge = r.read_bit()?;
        if !is_edge {
            let flags = r.read_ub(5)? as u8;
            if flags == 0 {
                r.align_byte();
                break;
            }
            let state_new_styles = (flags & 0x10) != 0;
            let state_line_style = (flags & 0x08) != 0;
            let state_fill_style_1 = (flags & 0x04) != 0;
            let state_fill_style_0 = (flags & 0x02) != 0;
            let state_move_to = (flags & 0x01) != 0;

            let move_to = if state_move_to {
                let move_bits = r.read_ub(5)? as u8;
                let mx = r.read_sb(move_bits)?;
                let my = r.read_sb(move_bits)?;
                Some((mx, my))
            } else {
                None
            };
            let fill_style_0 = if state_fill_style_0 {
                Some(r.read_ub(num_fill_bits)?)
            } else {
                None
            };
            let fill_style_1 = if state_fill_style_1 {
                Some(r.read_ub(num_fill_bits)?)
            } else {
                None
            };
            let line_style = if state_line_style {
                Some(r.read_ub(num_line_bits)?)
            } else {
                None
            };
            let new_styles = if state_new_styles {
                if let Some(sv) = style_shape_ver.filter(|&v| v >= 2) {
                    r.align_byte();
                    let fills = read_fill_style_array(r, sv)?;
                    let lines = read_line_style_array(r, sv)?;
                    num_fill_bits = r.read_ub(4)? as u8;
                    num_line_bits = r.read_ub(4)? as u8;
                    Some((fills, lines))
                } else {
                    // DefineShape1 and plain SHAPE (font glyph / morph edges) do not support StateNewStyles.
                    None
                }
            } else {
                None
            };

            records.push(ShapeRecord::StyleChange(StyleChangeRecord {
                move_to,
                fill_style_0,
                fill_style_1,
                line_style,
                new_styles,
            }));
        } else {
            let is_straight = r.read_bit()?;
            let nbits = (r.read_ub(4)? as u8) + 2;
            if is_straight {
                let general_line = r.read_bit()?;
                let (dx, dy) = if general_line {
                    (r.read_sb(nbits)?, r.read_sb(nbits)?)
                } else {
                    let vert_line = r.read_bit()?;
                    if vert_line {
                        (0, r.read_sb(nbits)?)
                    } else {
                        (r.read_sb(nbits)?, 0)
                    }
                };
                records.push(ShapeRecord::StraightEdge { dx, dy });
            } else {
                let control_dx = r.read_sb(nbits)?;
                let control_dy = r.read_sb(nbits)?;
                let anchor_dx = r.read_sb(nbits)?;
                let anchor_dy = r.read_sb(nbits)?;
                records.push(ShapeRecord::CurvedEdge {
                    control_dx,
                    control_dy,
                    anchor_dx,
                    anchor_dy,
                });
            }
        }
    }

    Ok(records)
}

// ============================================================================
// Encode: DefineShape1..4 & Plain SHAPE
// ============================================================================

/// Encodes a [`SwfShapeWithStyle`] into exact MSB-first SWF `SHAPEWITHSTYLE` bytes.
pub fn encode_shape_with_style(
    shape: &SwfShapeWithStyle,
    version: ShapeVersion,
) -> Result<Vec<u8>, VgError> {
    let shape_ver = version.version_num();
    let mut w = BitWriter::new();
    write_fill_style_array(&mut w, &shape.fill_styles, shape_ver)?;
    write_line_style_array(&mut w, &shape.line_styles, shape_ver)?;
    let init_fill_bits = style_index_bits(shape.fill_styles.len())?;
    let init_line_bits = style_index_bits(shape.line_styles.len())?;
    write_shape_records(
        &mut w,
        &shape.records,
        init_fill_bits,
        init_line_bits,
        Some(shape_ver),
    )?;
    Ok(w.into_bytes())
}

/// Encodes a plain `SHAPE` record stream (e.g. font glyph or morph shape edge list).
pub fn encode_plain_shape(
    records: &[ShapeRecord],
    fill_bits: u8,
    line_bits: u8,
) -> Result<Vec<u8>, VgError> {
    if fill_bits > 15 || line_bits > 15 {
        return Err(VgError::Encode(format!(
            "plain SHAPE bit width exceeds UB[4] (fill_bits={fill_bits}, line_bits={line_bits})"
        )));
    }
    let mut w = BitWriter::new();
    write_shape_records(&mut w, records, fill_bits, line_bits, None)?;
    Ok(w.into_bytes())
}

fn style_index_bits(count: usize) -> Result<u8, VgError> {
    let count_u32 = u32::try_from(count)
        .map_err(|_| VgError::Encode("style array length exceeds u32::MAX".to_owned()))?;
    let bits = min_unsigned_bits(count_u32);
    if bits > 15 {
        return Err(VgError::Encode(format!(
            "style array count {count} requires {bits} index bits (SWF UB[4] max is 15)"
        )));
    }
    Ok(bits)
}

fn write_style_count(w: &mut BitWriter, count: usize, shape_ver: u8) -> Result<(), VgError> {
    if count < 0xFF {
        w.write_u8(count as u8);
    } else if shape_ver >= 2 {
        let ext = u16::try_from(count).map_err(|_| {
            VgError::Encode(format!("style array length {count} exceeds u16::MAX"))
        })?;
        w.write_u8(0xFF);
        w.write_u16(ext);
    } else if count == 0xFF {
        w.write_u8(0xFF);
    } else {
        return Err(VgError::Encode(format!(
            "DefineShape1 style count {count} exceeds 255 (use DefineShape2+)"
        )));
    }
    Ok(())
}

fn write_fill_style_array(
    w: &mut BitWriter,
    fills: &[SwfFillStyle],
    shape_ver: u8,
) -> Result<(), VgError> {
    write_style_count(w, fills.len(), shape_ver)?;
    for f in fills {
        write_fill_style(w, f, shape_ver)?;
    }
    Ok(())
}

fn write_fill_style(
    w: &mut BitWriter,
    fill: &SwfFillStyle,
    shape_ver: u8,
) -> Result<(), VgError> {
    let has_alpha = shape_ver >= 3;
    match fill {
        SwfFillStyle::Solid(c) => {
            w.write_u8(0x00);
            if has_alpha {
                w.write_rgba(*c);
            } else {
                w.write_rgb(c.rgb());
            }
        }
        SwfFillStyle::LinearGradient {
            matrix,
            spread,
            interpolation,
            stops,
        }
        | SwfFillStyle::RadialGradient {
            matrix,
            spread,
            interpolation,
            stops,
        }
        | SwfFillStyle::FocalGradient {
            matrix,
            spread,
            interpolation,
            stops,
            ..
        } => {
            let ftype = match fill {
                SwfFillStyle::LinearGradient { .. } => 0x10u8,
                SwfFillStyle::RadialGradient { .. } => 0x12u8,
                SwfFillStyle::FocalGradient { .. } => 0x13u8,
                _ => unreachable!(),
            };
            if stops.len() > 15 {
                return Err(VgError::Encode(format!(
                    "SWF gradient has {} stops (max 15)",
                    stops.len()
                )));
            }
            w.write_u8(ftype);
            w.write_matrix(matrix)?;
            let grad_hdr =
                (spread.to_u8() << 6) | (interpolation.to_u8() << 4) | (stops.len() as u8 & 0x0F);
            w.write_u8(grad_hdr);
            for s in stops {
                w.write_u8(s.ratio);
                if has_alpha {
                    w.write_rgba(s.color);
                } else {
                    w.write_rgb(s.color.rgb());
                }
            }
            if let SwfFillStyle::FocalGradient { focal_point, .. } = fill {
                w.write_i16(focal_point.raw());
            }
        }
        SwfFillStyle::Bitmap {
            bitmap_id,
            matrix,
            repeat,
            smoothed,
        } => {
            let ftype = match (*repeat, *smoothed) {
                (true, true) => 0x40u8,
                (false, true) => 0x41u8,
                (true, false) => 0x42u8,
                (false, false) => 0x43u8,
            };
            w.write_u8(ftype);
            w.write_u16(bitmap_id.0);
            w.write_matrix(matrix)?;
        }
    }
    Ok(())
}

fn write_line_style_array(
    w: &mut BitWriter,
    lines: &[SwfLineStyle],
    shape_ver: u8,
) -> Result<(), VgError> {
    write_style_count(w, lines.len(), shape_ver)?;
    for l in lines {
        write_line_style(w, l, shape_ver)?;
    }
    Ok(())
}

fn write_line_style(
    w: &mut BitWriter,
    line: &SwfLineStyle,
    shape_ver: u8,
) -> Result<(), VgError> {
    w.write_u16(line.width);
    if shape_ver < 4 {
        let color = match &line.fill {
            SwfFillStyle::Solid(c) => *c,
            _ => Rgba::OPAQUE_BLACK,
        };
        if shape_ver >= 3 {
            w.write_rgba(color);
        } else {
            w.write_rgb(color.rgb());
        }
        return Ok(());
    }

    let use_fill = line.has_fill_flag || !matches!(line.fill, SwfFillStyle::Solid(_));
    w.write_ub(u32::from(line.start_cap.to_u8()), 2);
    w.write_ub(u32::from(line.join.to_u8()), 2);
    w.write_bit(use_fill);
    w.write_bit(line.no_hscale);
    w.write_bit(line.no_vscale);
    w.write_bit(line.pixel_hinting);
    w.write_ub(0, 5); // Reserved
    w.write_bit(line.no_close);
    w.write_ub(u32::from(line.end_cap.to_u8()), 2);

    if line.join == SwfLineJoin::Miter {
        w.write_u16(line.miter_limit);
    }
    if use_fill {
        write_fill_style(w, &line.fill, 4)?;
    } else if let SwfFillStyle::Solid(c) = line.fill {
        w.write_rgba(c);
    }
    Ok(())
}

fn write_shape_records(
    w: &mut BitWriter,
    records: &[ShapeRecord],
    mut num_fill_bits: u8,
    mut num_line_bits: u8,
    style_shape_ver: Option<u8>,
) -> Result<(), VgError> {
    w.align_byte();
    w.write_ub(u32::from(num_fill_bits), 4);
    w.write_ub(u32::from(num_line_bits), 4);

    for rec in records {
        match rec {
            ShapeRecord::StyleChange(sc) => {
                if sc.new_styles.is_some() && style_shape_ver == Some(1) {
                    return Err(VgError::Encode(
                        "DefineShape1 does not support StateNewStyles (use DefineShape2+)".to_owned(),
                    ));
                }
                let has_new = sc.new_styles.is_some() && style_shape_ver.is_some_and(|v| v >= 2);
                let mut flags = 0u8;
                if sc.move_to.is_some() {
                    flags |= 0x01;
                }
                if sc.fill_style_0.is_some() {
                    flags |= 0x02;
                }
                if sc.fill_style_1.is_some() {
                    flags |= 0x04;
                }
                if sc.line_style.is_some() {
                    flags |= 0x08;
                }
                if has_new {
                    flags |= 0x10;
                }
                if flags == 0 {
                    continue;
                }
                w.write_bit(false); // TypeFlag = 0
                w.write_ub(u32::from(flags), 5);

                if let Some((mx, my)) = sc.move_to {
                    let mb = min_signed_bits(mx).max(min_signed_bits(my));
                    if mb > 31 {
                        return Err(VgError::Encode(format!(
                            "StyleChange MoveTo ({mx}, {my}) requires {mb} bits (max 31)"
                        )));
                    }
                    w.write_ub(u32::from(mb), 5);
                    w.write_sb(mx, mb);
                    w.write_sb(my, mb);
                }
                if let Some(f0) = sc.fill_style_0 {
                    if min_unsigned_bits(f0) > num_fill_bits {
                        return Err(VgError::Encode(format!(
                            "fill_style_0 index {f0} exceeds current NumFillBits ({num_fill_bits})"
                        )));
                    }
                    w.write_ub(f0, num_fill_bits);
                }
                if let Some(f1) = sc.fill_style_1 {
                    if min_unsigned_bits(f1) > num_fill_bits {
                        return Err(VgError::Encode(format!(
                            "fill_style_1 index {f1} exceeds current NumFillBits ({num_fill_bits})"
                        )));
                    }
                    w.write_ub(f1, num_fill_bits);
                }
                if let Some(ls) = sc.line_style {
                    if min_unsigned_bits(ls) > num_line_bits {
                        return Err(VgError::Encode(format!(
                            "line_style index {ls} exceeds current NumLineBits ({num_line_bits})"
                        )));
                    }
                    w.write_ub(ls, num_line_bits);
                }
                if has_new {
                    if let (Some((ref fills, ref lines)), Some(sv)) =
                        (&sc.new_styles, style_shape_ver)
                    {
                        w.align_byte();
                        write_fill_style_array(w, fills, sv)?;
                        write_line_style_array(w, lines, sv)?;
                        num_fill_bits = style_index_bits(fills.len())?;
                        num_line_bits = style_index_bits(lines.len())?;
                        w.write_ub(u32::from(num_fill_bits), 4);
                        w.write_ub(u32::from(num_line_bits), 4);
                    }
                }
            }
            ShapeRecord::StraightEdge { dx, dy } => {
                write_straight_edge_split(w, *dx, *dy);
            }
            ShapeRecord::CurvedEdge {
                control_dx,
                control_dy,
                anchor_dx,
                anchor_dy,
            } => {
                write_curved_edge_split(w, *control_dx, *control_dy, *anchor_dx, *anchor_dy, 0);
            }
        }
    }

    // EndShapeRecord: 6 zero bits + byte align
    w.write_ub(0, 6);
    w.align_byte();
    Ok(())
}

/// Emits a `StraightEdgeRecord`, automatically subdividing deltas outside `SB[17]` (`-65536..=65535`).
fn write_straight_edge_split(w: &mut BitWriter, dx: i32, dy: i32) {
    if (MIN_EDGE_DELTA..=MAX_EDGE_DELTA).contains(&dx)
        && (MIN_EDGE_DELTA..=MAX_EDGE_DELTA).contains(&dy)
    {
        write_single_straight_edge(w, dx, dy);
        return;
    }
    let max_abs = (i64::from(dx).abs()).max(i64::from(dy).abs());
    let steps = ((max_abs + 65_534) / 65_535).max(2);
    let mut prev_x = 0i64;
    let mut prev_y = 0i64;
    for k in 1..=steps {
        let cur_x = (i64::from(dx) * k) / steps;
        let cur_y = (i64::from(dy) * k) / steps;
        write_single_straight_edge(w, (cur_x - prev_x) as i32, (cur_y - prev_y) as i32);
        prev_x = cur_x;
        prev_y = cur_y;
    }
}

fn write_single_straight_edge(w: &mut BitWriter, dx: i32, dy: i32) {
    let nbits = min_signed_bits(dx).max(min_signed_bits(dy)).clamp(2, 17);
    w.write_bit(true); // TypeFlag = 1
    w.write_bit(true); // StraightFlag = 1
    w.write_ub(u32::from(nbits - 2), 4);
    if dx != 0 && dy != 0 {
        w.write_bit(true); // GeneralLineFlag = 1
        w.write_sb(dx, nbits);
        w.write_sb(dy, nbits);
    } else if dx == 0 {
        w.write_bit(false); // GeneralLineFlag = 0
        w.write_bit(true); // VertLineFlag = 1
        w.write_sb(dy, nbits);
    } else {
        w.write_bit(false); // GeneralLineFlag = 0
        w.write_bit(false); // VertLineFlag = 0
        w.write_sb(dx, nbits);
    }
}

/// Emits a `CurvedEdgeRecord`, subdividing at `t = 0.5` via de Casteljau if any delta exceeds `SB[17]`.
fn write_curved_edge_split(
    w: &mut BitWriter,
    cdx: i32,
    cdy: i32,
    adx: i32,
    ady: i32,
    depth: u8,
) {
    let fits = [cdx, cdy, adx, ady]
        .into_iter()
        .all(|v| (MIN_EDGE_DELTA..=MAX_EDGE_DELTA).contains(&v));
    if fits || depth >= 12 {
        let nbits = [cdx, cdy, adx, ady]
            .into_iter()
            .map(min_signed_bits)
            .max()
            .unwrap_or(2)
            .clamp(2, 17);
        w.write_bit(true); // TypeFlag = 1
        w.write_bit(false); // StraightFlag = 0
        w.write_ub(u32::from(nbits - 2), 4);
        w.write_sb(cdx.clamp(MIN_EDGE_DELTA, MAX_EDGE_DELTA), nbits);
        w.write_sb(cdy.clamp(MIN_EDGE_DELTA, MAX_EDGE_DELTA), nbits);
        w.write_sb(adx.clamp(MIN_EDGE_DELTA, MAX_EDGE_DELTA), nbits);
        w.write_sb(ady.clamp(MIN_EDGE_DELTA, MAX_EDGE_DELTA), nbits);
        return;
    }

    // Relative coordinates: P0 = (0, 0), C = (cdx, cdy), P2 = (cdx + adx, cdy + ady)
    let cx = i64::from(cdx);
    let cy = i64::from(cdy);
    let p2x = cx + i64::from(adx);
    let p2y = cy + i64::from(ady);

    let q0x = cx / 2;
    let q0y = cy / 2;
    let q1x = (cx + p2x) / 2;
    let q1y = (cy + p2y) / 2;
    let mx = (q0x + q1x) / 2;
    let my = (q0y + q1y) / 2;

    write_curved_edge_split(
        w,
        q0x as i32,
        q0y as i32,
        (mx - q0x) as i32,
        (my - q0y) as i32,
        depth + 1,
    );
    write_curved_edge_split(
        w,
        (q1x - mx) as i32,
        (q1y - my) as i32,
        (p2x - q1x) as i32,
        (p2y - q1y) as i32,
        depth + 1,
    );
}

// ============================================================================
// Decode & Encode: DefineMorphShape1..2
// ============================================================================

/// Decodes a `DefineMorphShape` (`is_v2 = false`) or `DefineMorphShape2` (`is_v2 = true`) payload.
pub fn decode_morph_shape_data(
    bytes: &[u8],
    end_edges_offset: u32,
    is_v2: bool,
) -> Result<SwfMorphShapeData, VgError> {
    let mut r = BitReader::new(bytes, 0);
    let fill_styles = read_morph_fill_style_array(&mut r)?;
    let line_styles = read_morph_line_style_array(&mut r, is_v2)?;
    let start_edges = read_shape_records(&mut r, None)?;

    let end_off = end_edges_offset as usize;
    let end_edges = if end_off < bytes.len() {
        r.set_pos(end_off)?;
        read_shape_records(&mut r, None)?
    } else if !r.is_eof() {
        read_shape_records(&mut r, None)?
    } else {
        Vec::new()
    };

    Ok(SwfMorphShapeData {
        fill_styles,
        line_styles,
        start_edges,
        end_edges,
    })
}

/// Encodes [`SwfMorphShapeData`] into `(morph_data_bytes, end_edges_offset)`.
pub fn encode_morph_shape_data(
    data: &SwfMorphShapeData,
    is_v2: bool,
) -> Result<(Vec<u8>, u32), VgError> {
    let mut w = BitWriter::new();
    write_morph_fill_style_array(&mut w, &data.fill_styles)?;
    write_morph_line_style_array(&mut w, &data.line_styles, is_v2)?;

    let start_fill_bits = style_index_bits(data.fill_styles.len())?;
    let start_line_bits = style_index_bits(data.line_styles.len())?;
    write_shape_records(&mut w, &data.start_edges, start_fill_bits, start_line_bits, None)?;

    let end_edges_offset = u32::try_from(w.len())
        .map_err(|_| VgError::Encode("DefineMorphShape end_edges_offset exceeds u32::MAX".to_owned()))?;
    write_shape_records(&mut w, &data.end_edges, 0, 0, None)?;

    Ok((w.into_bytes(), end_edges_offset))
}

fn read_morph_fill_style_array(r: &mut BitReader<'_>) -> Result<Vec<MorphFillStyle>, VgError> {
    let count = read_style_count(r, 2)?;
    let mut out = Vec::with_capacity(count.min(4096));
    for _ in 0..count {
        out.push(read_morph_fill_style(r)?);
    }
    Ok(out)
}

fn read_morph_fill_style(r: &mut BitReader<'_>) -> Result<MorphFillStyle, VgError> {
    let ftype = r.read_u8()?;
    match ftype {
        0x00 => {
            let start_color = r.read_rgba()?;
            let end_color = r.read_rgba()?;
            Ok(MorphFillStyle::Solid {
                start_color,
                end_color,
            })
        }
        0x10 | 0x12 | 0x13 => {
            let start_matrix = r.read_matrix()?;
            let end_matrix = r.read_matrix()?;
            let hdr = r.read_u8()?;
            let spread = SwfSpreadMode::from_u8(hdr >> 6);
            let interpolation = SwfInterpolationMode::from_u8((hdr >> 4) & 0x03);
            let num_grads = usize::from(hdr & 0x0F);
            let mut stops = Vec::with_capacity(num_grads);
            for _ in 0..num_grads {
                let start_ratio = r.read_u8()?;
                let start_color = r.read_rgba()?;
                let end_ratio = r.read_u8()?;
                let end_color = r.read_rgba()?;
                stops.push(MorphGradientStop {
                    start_ratio,
                    start_color,
                    end_ratio,
                    end_color,
                });
            }
            match ftype {
                0x10 => Ok(MorphFillStyle::LinearGradient {
                    start_matrix,
                    end_matrix,
                    spread,
                    interpolation,
                    stops,
                }),
                0x12 => Ok(MorphFillStyle::RadialGradient {
                    start_matrix,
                    end_matrix,
                    spread,
                    interpolation,
                    stops,
                }),
                _ => {
                    let start_focal_point = Fixed8::from_raw(r.read_i16()?);
                    let end_focal_point = Fixed8::from_raw(r.read_i16()?);
                    Ok(MorphFillStyle::FocalGradient {
                        start_matrix,
                        end_matrix,
                        spread,
                        interpolation,
                        stops,
                        start_focal_point,
                        end_focal_point,
                    })
                }
            }
        }
        0x40..=0x43 => {
            let bitmap_id = CharacterId(r.read_u16()?);
            let start_matrix = r.read_matrix()?;
            let end_matrix = r.read_matrix()?;
            let repeat = matches!(ftype, 0x40 | 0x42);
            let smoothed = matches!(ftype, 0x40 | 0x41);
            Ok(MorphFillStyle::Bitmap {
                bitmap_id,
                start_matrix,
                end_matrix,
                repeat,
                smoothed,
            })
        }
        other => Err(VgError::BitstreamCorrupt {
            byte_offset: r.abs_pos(),
            detail: format!("unknown SWF MorphFillStyleType 0x{other:02X}"),
        }),
    }
}

fn read_morph_line_style_array(
    r: &mut BitReader<'_>,
    is_v2: bool,
) -> Result<Vec<MorphLineStyle>, VgError> {
    let count = read_style_count(r, 2)?;
    let mut out = Vec::with_capacity(count.min(4096));
    for _ in 0..count {
        let start_width = r.read_u16()?;
        let end_width = r.read_u16()?;
        if !is_v2 {
            let start_color = r.read_rgba()?;
            let end_color = r.read_rgba()?;
            out.push(MorphLineStyle {
                start_width,
                end_width,
                start_cap: SwfLineCap::Round,
                end_cap: SwfLineCap::Round,
                join: SwfLineJoin::Round,
                miter_limit: 0x0300,
                no_hscale: false,
                no_vscale: false,
                pixel_hinting: false,
                no_close: false,
                has_fill_flag: false,
                fill: MorphFillStyle::Solid {
                    start_color,
                    end_color,
                },
            });
        } else {
            let start_cap = SwfLineCap::from_u8(r.read_ub(2)? as u8);
            let join = SwfLineJoin::from_u8(r.read_ub(2)? as u8);
            let has_fill_flag = r.read_bit()?;
            let no_hscale = r.read_bit()?;
            let no_vscale = r.read_bit()?;
            let pixel_hinting = r.read_bit()?;
            let _reserved = r.read_ub(5)?;
            let no_close = r.read_bit()?;
            let end_cap = SwfLineCap::from_u8(r.read_ub(2)? as u8);
            let miter_limit = if join == SwfLineJoin::Miter {
                r.read_u16()?
            } else {
                0x0300
            };
            let fill = if has_fill_flag {
                read_morph_fill_style(r)?
            } else {
                let start_color = r.read_rgba()?;
                let end_color = r.read_rgba()?;
                MorphFillStyle::Solid {
                    start_color,
                    end_color,
                }
            };
            out.push(MorphLineStyle {
                start_width,
                end_width,
                start_cap,
                end_cap,
                join,
                miter_limit,
                no_hscale,
                no_vscale,
                pixel_hinting,
                no_close,
                has_fill_flag,
                fill,
            });
        }
    }
    Ok(out)
}

fn write_morph_fill_style_array(
    w: &mut BitWriter,
    fills: &[MorphFillStyle],
) -> Result<(), VgError> {
    write_style_count(w, fills.len(), 2)?;
    for f in fills {
        write_morph_fill_style(w, f)?;
    }
    Ok(())
}

fn write_morph_fill_style(w: &mut BitWriter, fill: &MorphFillStyle) -> Result<(), VgError> {
    match fill {
        MorphFillStyle::Solid {
            start_color,
            end_color,
        } => {
            w.write_u8(0x00);
            w.write_rgba(*start_color);
            w.write_rgba(*end_color);
        }
        MorphFillStyle::LinearGradient {
            start_matrix,
            end_matrix,
            spread,
            interpolation,
            stops,
        }
        | MorphFillStyle::RadialGradient {
            start_matrix,
            end_matrix,
            spread,
            interpolation,
            stops,
        }
        | MorphFillStyle::FocalGradient {
            start_matrix,
            end_matrix,
            spread,
            interpolation,
            stops,
            ..
        } => {
            let ftype = match fill {
                MorphFillStyle::LinearGradient { .. } => 0x10u8,
                MorphFillStyle::RadialGradient { .. } => 0x12u8,
                MorphFillStyle::FocalGradient { .. } => 0x13u8,
                _ => unreachable!(),
            };
            if stops.len() > 15 {
                return Err(VgError::Encode(format!(
                    "SWF morph gradient has {} stops (max 15)",
                    stops.len()
                )));
            }
            w.write_u8(ftype);
            w.write_matrix(start_matrix)?;
            w.write_matrix(end_matrix)?;
            let hdr =
                (spread.to_u8() << 6) | (interpolation.to_u8() << 4) | (stops.len() as u8 & 0x0F);
            w.write_u8(hdr);
            for s in stops {
                w.write_u8(s.start_ratio);
                w.write_rgba(s.start_color);
                w.write_u8(s.end_ratio);
                w.write_rgba(s.end_color);
            }
            if let MorphFillStyle::FocalGradient {
                start_focal_point,
                end_focal_point,
                ..
            } = fill
            {
                w.write_i16(start_focal_point.raw());
                w.write_i16(end_focal_point.raw());
            }
        }
        MorphFillStyle::Bitmap {
            bitmap_id,
            start_matrix,
            end_matrix,
            repeat,
            smoothed,
        } => {
            let ftype = match (*repeat, *smoothed) {
                (true, true) => 0x40u8,
                (false, true) => 0x41u8,
                (true, false) => 0x42u8,
                (false, false) => 0x43u8,
            };
            w.write_u8(ftype);
            w.write_u16(bitmap_id.0);
            w.write_matrix(start_matrix)?;
            w.write_matrix(end_matrix)?;
        }
    }
    Ok(())
}

fn write_morph_line_style_array(
    w: &mut BitWriter,
    lines: &[MorphLineStyle],
    is_v2: bool,
) -> Result<(), VgError> {
    write_style_count(w, lines.len(), 2)?;
    for l in lines {
        w.write_u16(l.start_width);
        w.write_u16(l.end_width);
        if !is_v2 {
            let (sc, ec) = match &l.fill {
                MorphFillStyle::Solid {
                    start_color,
                    end_color,
                } => (*start_color, *end_color),
                _ => (Rgba::OPAQUE_BLACK, Rgba::OPAQUE_BLACK),
            };
            w.write_rgba(sc);
            w.write_rgba(ec);
        } else {
            let use_fill = l.has_fill_flag || !matches!(l.fill, MorphFillStyle::Solid { .. });
            w.write_ub(u32::from(l.start_cap.to_u8()), 2);
            w.write_ub(u32::from(l.join.to_u8()), 2);
            w.write_bit(use_fill);
            w.write_bit(l.no_hscale);
            w.write_bit(l.no_vscale);
            w.write_bit(l.pixel_hinting);
            w.write_ub(0, 5);
            w.write_bit(l.no_close);
            w.write_ub(u32::from(l.end_cap.to_u8()), 2);
            if l.join == SwfLineJoin::Miter {
                w.write_u16(l.miter_limit);
            }
            if use_fill {
                write_morph_fill_style(w, &l.fill)?;
            } else if let MorphFillStyle::Solid {
                start_color,
                end_color,
            } = l.fill
            {
                w.write_rgba(start_color);
                w.write_rgba(end_color);
            }
        }
    }
    Ok(())
}

// ============================================================================
// Bitmap Reference Extraction & Morph Ratio Interpolation
// ============================================================================

/// Collects all unique valid bitmap `CharacterId`s referenced across all styles & `StateNewStyles`.
pub fn collect_shape_bitmap_refs(shape: &SwfShapeWithStyle) -> Vec<CharacterId> {
    let mut refs = Vec::new();
    let mut visit_fill = |f: &SwfFillStyle| {
        if let SwfFillStyle::Bitmap { bitmap_id, .. } = f {
            if !bitmap_id.is_stage()
                && *bitmap_id != CharacterId::INVALID_BITMAP_SENTINEL
                && !refs.contains(bitmap_id)
            {
                refs.push(*bitmap_id);
            }
        }
    };
    for f in &shape.fill_styles {
        visit_fill(f);
    }
    for l in &shape.line_styles {
        visit_fill(&l.fill);
    }
    for rec in &shape.records {
        if let ShapeRecord::StyleChange(sc) = rec {
            if let Some((ref fills, ref lines)) = sc.new_styles {
                for f in fills {
                    visit_fill(f);
                }
                for l in lines {
                    visit_fill(&l.fill);
                }
            }
        }
    }
    refs
}

/// Collects all unique valid bitmap `CharacterId`s referenced inside [`SwfMorphShapeData`].
pub fn collect_morph_bitmap_refs(data: &SwfMorphShapeData) -> Vec<CharacterId> {
    let mut refs = Vec::new();
    let mut visit_fill = |f: &MorphFillStyle| {
        if let MorphFillStyle::Bitmap { bitmap_id, .. } = f {
            if !bitmap_id.is_stage()
                && *bitmap_id != CharacterId::INVALID_BITMAP_SENTINEL
                && !refs.contains(bitmap_id)
            {
                refs.push(*bitmap_id);
            }
        }
    };
    for f in &data.fill_styles {
        visit_fill(f);
    }
    for l in &data.line_styles {
        visit_fill(&l.fill);
    }
    refs
}

/// Linearly interpolates a [`SwfMorphShapeData`] at SWF `ratio` (`0..=65535`) into a standard
/// [`SwfShapeWithStyle`] suitable for extraction or rasterization.
pub fn interpolate_morph_shape(data: &SwfMorphShapeData, ratio: u16) -> SwfShapeWithStyle {
    let t = f64::from(ratio) / 65535.0;
    let lerp_u8 = |a: u8, b: u8| -> u8 { (f64::from(a) + (f64::from(b) - f64::from(a)) * t).round().clamp(0.0, 255.0) as u8 };
    let lerp_i32 = |a: i32, b: i32| -> i32 { (f64::from(a) + (f64::from(b) - f64::from(a)) * t).round() as i32 };
    let lerp_u16 = |a: u16, b: u16| -> u16 { (f64::from(a) + (f64::from(b) - f64::from(a)) * t).round().clamp(0.0, 65535.0) as u16 };
    let lerp_rgba = |a: Rgba, b: Rgba| -> Rgba {
        Rgba::new(
            lerp_u8(a.r, b.r),
            lerp_u8(a.g, b.g),
            lerp_u8(a.b, b.b),
            lerp_u8(a.a, b.a),
        )
    };
    let lerp_matrix = |a: &Matrix2D, b: &Matrix2D| -> Matrix2D {
        Matrix2D {
            a: Fixed16::from_raw(lerp_i32(a.a.raw(), b.a.raw())),
            b: Fixed16::from_raw(lerp_i32(a.b.raw(), b.b.raw())),
            c: Fixed16::from_raw(lerp_i32(a.c.raw(), b.c.raw())),
            d: Fixed16::from_raw(lerp_i32(a.d.raw(), b.d.raw())),
            tx: Twips(lerp_i32(a.tx.0, b.tx.0)),
            ty: Twips(lerp_i32(a.ty.0, b.ty.0)),
        }
    };
    let lerp_fill = |mf: &MorphFillStyle| -> SwfFillStyle {
        match mf {
            MorphFillStyle::Solid {
                start_color,
                end_color,
            } => SwfFillStyle::Solid(lerp_rgba(*start_color, *end_color)),
            MorphFillStyle::LinearGradient {
                start_matrix,
                end_matrix,
                spread,
                interpolation,
                stops,
            } => SwfFillStyle::LinearGradient {
                matrix: lerp_matrix(start_matrix, end_matrix),
                spread: *spread,
                interpolation: *interpolation,
                stops: stops
                    .iter()
                    .map(|s| SwfGradientStop {
                        ratio: lerp_u8(s.start_ratio, s.end_ratio),
                        color: lerp_rgba(s.start_color, s.end_color),
                    })
                    .collect(),
            },
            MorphFillStyle::RadialGradient {
                start_matrix,
                end_matrix,
                spread,
                interpolation,
                stops,
            } => SwfFillStyle::RadialGradient {
                matrix: lerp_matrix(start_matrix, end_matrix),
                spread: *spread,
                interpolation: *interpolation,
                stops: stops
                    .iter()
                    .map(|s| SwfGradientStop {
                        ratio: lerp_u8(s.start_ratio, s.end_ratio),
                        color: lerp_rgba(s.start_color, s.end_color),
                    })
                    .collect(),
            },
            MorphFillStyle::FocalGradient {
                start_matrix,
                end_matrix,
                spread,
                interpolation,
                stops,
                start_focal_point,
                end_focal_point,
            } => SwfFillStyle::FocalGradient {
                matrix: lerp_matrix(start_matrix, end_matrix),
                spread: *spread,
                interpolation: *interpolation,
                stops: stops
                    .iter()
                    .map(|s| SwfGradientStop {
                        ratio: lerp_u8(s.start_ratio, s.end_ratio),
                        color: lerp_rgba(s.start_color, s.end_color),
                    })
                    .collect(),
                focal_point: Fixed8::from_raw(lerp_i32(
                    i32::from(start_focal_point.raw()),
                    i32::from(end_focal_point.raw()),
                ) as i16),
            },
            MorphFillStyle::Bitmap {
                bitmap_id,
                start_matrix,
                end_matrix,
                repeat,
                smoothed,
            } => SwfFillStyle::Bitmap {
                bitmap_id: *bitmap_id,
                matrix: lerp_matrix(start_matrix, end_matrix),
                repeat: *repeat,
                smoothed: *smoothed,
            },
        }
    };

    let fill_styles: Vec<SwfFillStyle> = data.fill_styles.iter().map(lerp_fill).collect();
    let line_styles: Vec<SwfLineStyle> = data
        .line_styles
        .iter()
        .map(|ml| SwfLineStyle {
            width: lerp_u16(ml.start_width, ml.end_width),
            start_cap: ml.start_cap,
            end_cap: ml.end_cap,
            join: ml.join,
            miter_limit: ml.miter_limit,
            no_hscale: ml.no_hscale,
            no_vscale: ml.no_vscale,
            pixel_hinting: ml.pixel_hinting,
            no_close: ml.no_close,
            has_fill_flag: ml.has_fill_flag,
            fill: lerp_fill(&ml.fill),
        })
        .collect();

    if ratio == 0 || data.end_edges.is_empty() {
        return SwfShapeWithStyle {
            fill_styles,
            line_styles,
            records: data.start_edges.clone(),
        };
    }

    // Walk StartEdges and EndEdges in lockstep over geometric moves and edges.
    let mut end_iter = data.end_edges.iter().peekable();
    let mut out_records = Vec::with_capacity(data.start_edges.len());

    let mut s_pen = (0i32, 0i32);
    let mut e_pen = (0i32, 0i32);

    for s_rec in &data.start_edges {
        match s_rec {
            ShapeRecord::StyleChange(sc) => {
                let mut new_sc = sc.clone();
                if let Some((sx, sy)) = sc.move_to {
                    s_pen = (sx, sy);
                    // Advance end_iter past any StyleChange until we consume a MoveTo if present.
                    if let Some(ShapeRecord::StyleChange(esc)) = end_iter.peek().copied() {
                        end_iter.next();
                        if let Some((ex, ey)) = esc.move_to {
                            e_pen = (ex, ey);
                        }
                    }
                    new_sc.move_to = Some((lerp_i32(s_pen.0, e_pen.0), lerp_i32(s_pen.1, e_pen.1)));
                }
                out_records.push(ShapeRecord::StyleChange(new_sc));
            }
            ShapeRecord::StraightEdge { .. } | ShapeRecord::CurvedEdge { .. } => {
                // Skip any StyleChange without edges in end_iter
                while let Some(ShapeRecord::StyleChange(esc)) = end_iter.peek().copied() {
                    end_iter.next();
                    if let Some((ex, ey)) = esc.move_to {
                        e_pen = (ex, ey);
                    }
                }
                let e_rec = end_iter.next();
                let (s_is_curve, scx, scy, s2x, s2y) = match *s_rec {
                    ShapeRecord::StraightEdge { dx, dy } => {
                        let p2x = s_pen.0 + dx;
                        let p2y = s_pen.1 + dy;
                        let cx = s_pen.0 + dx / 2;
                        let cy = s_pen.1 + dy / 2;
                        (false, cx, cy, p2x, p2y)
                    }
                    ShapeRecord::CurvedEdge {
                        control_dx,
                        control_dy,
                        anchor_dx,
                        anchor_dy,
                    } => {
                        let cx = s_pen.0 + control_dx;
                        let cy = s_pen.1 + control_dy;
                        let p2x = cx + anchor_dx;
                        let p2y = cy + anchor_dy;
                        (true, cx, cy, p2x, p2y)
                    }
                    _ => unreachable!(),
                };
                let (e_is_curve, ecx, ecy, e2x, e2y) = match e_rec {
                    Some(ShapeRecord::StraightEdge { dx, dy }) => {
                        let p2x = e_pen.0 + *dx;
                        let p2y = e_pen.1 + *dy;
                        (false, e_pen.0 + *dx / 2, e_pen.1 + *dy / 2, p2x, p2y)
                    }
                    Some(ShapeRecord::CurvedEdge {
                        control_dx,
                        control_dy,
                        anchor_dx,
                        anchor_dy,
                    }) => {
                        let cx = e_pen.0 + *control_dx;
                        let cy = e_pen.1 + *control_dy;
                        (true, cx, cy, cx + *anchor_dx, cy + *anchor_dy)
                    }
                    _ => (s_is_curve, scx, scy, s2x, s2y),
                };

                let p0x = lerp_i32(s_pen.0, e_pen.0);
                let p0y = lerp_i32(s_pen.1, e_pen.1);
                let p2x = lerp_i32(s2x, e2x);
                let p2y = lerp_i32(s2y, e2y);

                if !s_is_curve && !e_is_curve {
                    out_records.push(ShapeRecord::StraightEdge {
                        dx: p2x - p0x,
                        dy: p2y - p0y,
                    });
                } else {
                    let cx = lerp_i32(scx, ecx);
                    let cy = lerp_i32(scy, ecy);
                    out_records.push(ShapeRecord::CurvedEdge {
                        control_dx: cx - p0x,
                        control_dy: cy - p0y,
                        anchor_dx: p2x - cx,
                        anchor_dy: p2y - cy,
                    });
                }
                s_pen = (s2x, s2y);
                e_pen = (e2x, e2y);
            }
        }
    }

    SwfShapeWithStyle {
        fill_styles,
        line_styles,
        records: out_records,
    }
}
