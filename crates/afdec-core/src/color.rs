//! Color and SWF `CXFORM` / `CXFORMWITHALPHA` primitives (`Rgb`, `Rgba`, `RgbaHex`, `ColorTransform`).

use schemars::gen::SchemaGenerator;
use schemars::schema::{InstanceType, Schema, SchemaObject};
use schemars::JsonSchema;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;
use std::str::FromStr;
use thiserror::Error;

/// Error returned when parsing a hex color string into [`RgbaHex`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("invalid RGBA hex color \"{0}\": expected #RGB, #RGBA, #RRGGBB, or #RRGGBBAA")]
pub struct RgbaHexParseError(pub String);

/// 24-bit sRGB color without alpha.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, JsonSchema)]
pub struct Rgb {
    pub r: u8,
    pub g: u8,
    pub b: u8,
}

impl Rgb {
    pub const BLACK: Self = Self { r: 0, g: 0, b: 0 };
    pub const WHITE: Self = Self {
        r: 255,
        g: 255,
        b: 255,
    };

    #[inline]
    pub const fn new(r: u8, g: u8, b: u8) -> Self {
        Self { r, g, b }
    }

    #[inline]
    pub const fn with_alpha(self, a: u8) -> Rgba {
        Rgba {
            r: self.r,
            g: self.g,
            b: self.b,
            a,
        }
    }
}

/// 32-bit sRGBA color (straight / non-premultiplied alpha matching SWF `RGBA`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, JsonSchema)]
pub struct Rgba {
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub a: u8,
}

impl Rgba {
    pub const TRANSPARENT: Self = Self {
        r: 0,
        g: 0,
        b: 0,
        a: 0,
    };
    pub const OPAQUE_BLACK: Self = Self {
        r: 0,
        g: 0,
        b: 0,
        a: 255,
    };
    pub const OPAQUE_WHITE: Self = Self {
        r: 255,
        g: 255,
        b: 255,
        a: 255,
    };

    #[inline]
    pub const fn new(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self { r, g, b, a }
    }

    #[inline]
    pub const fn rgb(self) -> Rgb {
        Rgb {
            r: self.r,
            g: self.g,
            b: self.b,
        }
    }
}

impl From<Rgb> for Rgba {
    #[inline]
    fn from(value: Rgb) -> Self {
        value.with_alpha(255)
    }
}

/// JSON/DSL hex-encoded color wrapper around [`Rgba`] (`#RRGGBB` or `#RRGGBBAA`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct RgbaHex(pub Rgba);

impl RgbaHex {
    #[inline]
    pub const fn new(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self(Rgba::new(r, g, b, a))
    }

    /// Always formats as 8-digit `#RRGGBBAA`.
    pub fn to_hex_rgba8(self) -> String {
        format!(
            "#{:02X}{:02X}{:02X}{:02X}",
            self.0.r, self.0.g, self.0.b, self.0.a
        )
    }
}

impl From<Rgba> for RgbaHex {
    #[inline]
    fn from(value: Rgba) -> Self {
        Self(value)
    }
}

impl From<RgbaHex> for Rgba {
    #[inline]
    fn from(value: RgbaHex) -> Self {
        value.0
    }
}

impl fmt::Display for RgbaHex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0.a == 255 {
            write!(f, "#{:02X}{:02X}{:02X}", self.0.r, self.0.g, self.0.b)
        } else {
            write!(
                f,
                "#{:02X}{:02X}{:02X}{:02X}",
                self.0.r, self.0.g, self.0.b, self.0.a
            )
        }
    }
}

impl FromStr for RgbaHex {
    type Err = RgbaHexParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let hex = s
            .strip_prefix('#')
            .ok_or_else(|| RgbaHexParseError(s.to_owned()))?;
        if !hex.is_ascii() {
            return Err(RgbaHexParseError(s.to_owned()));
        }
        let parse_u8 = |chunk: &str| {
            u8::from_str_radix(chunk, 16).map_err(|_| RgbaHexParseError(s.to_owned()))
        };
        let expand_nibble = |chunk: &str| {
            parse_u8(chunk).map(|n| (n << 4) | n)
        };
        match hex.len() {
            3 => Ok(Self(Rgba::new(
                expand_nibble(&hex[0..1])?,
                expand_nibble(&hex[1..2])?,
                expand_nibble(&hex[2..3])?,
                255,
            ))),
            4 => Ok(Self(Rgba::new(
                expand_nibble(&hex[0..1])?,
                expand_nibble(&hex[1..2])?,
                expand_nibble(&hex[2..3])?,
                expand_nibble(&hex[3..4])?,
            ))),
            6 => Ok(Self(Rgba::new(
                parse_u8(&hex[0..2])?,
                parse_u8(&hex[2..4])?,
                parse_u8(&hex[4..6])?,
                255,
            ))),
            8 => Ok(Self(Rgba::new(
                parse_u8(&hex[0..2])?,
                parse_u8(&hex[2..4])?,
                parse_u8(&hex[4..6])?,
                parse_u8(&hex[6..8])?,
            ))),
            _ => Err(RgbaHexParseError(s.to_owned())),
        }
    }
}

impl Serialize for RgbaHex {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for RgbaHex {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        s.parse().map_err(serde::de::Error::custom)
    }
}

impl JsonSchema for RgbaHex {
    fn schema_name() -> String {
        "RgbaHex".to_owned()
    }

    fn json_schema(_generator: &mut SchemaGenerator) -> Schema {
        Schema::Object(SchemaObject {
            instance_type: Some(InstanceType::String.into()),
            format: Some("rgba-hex".to_owned()),
            ..Default::default()
        })
    }
}

/// Exact SWF `CXFORM` / `CXFORMWITHALPHA` multiplicative and additive color transform.
///
/// Multipliers are 8.8 signed fixed-point (`256 == 1.0`); additive offsets are signed integers
/// (typically `-255..=255`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
pub struct ColorTransform {
    pub r_mult: i16,
    pub g_mult: i16,
    pub b_mult: i16,
    pub a_mult: i16,
    pub r_add: i16,
    pub g_add: i16,
    pub b_add: i16,
    pub a_add: i16,
}

impl ColorTransform {
    /// Identity color transform (`*_mult = 256`, `*_add = 0`).
    pub const IDENTITY: Self = Self {
        r_mult: 256,
        g_mult: 256,
        b_mult: 256,
        a_mult: 256,
        r_add: 0,
        g_add: 0,
        b_add: 0,
        a_add: 0,
    };

    #[inline]
    pub const fn has_mult_rgb(&self) -> bool {
        self.r_mult != 256 || self.g_mult != 256 || self.b_mult != 256
    }

    #[inline]
    pub const fn has_mult_rgba(&self) -> bool {
        self.has_mult_rgb() || self.a_mult != 256
    }

    #[inline]
    pub const fn has_add_rgb(&self) -> bool {
        self.r_add != 0 || self.g_add != 0 || self.b_add != 0
    }

    #[inline]
    pub const fn has_add_rgba(&self) -> bool {
        self.has_add_rgb() || self.a_add != 0
    }

    /// Applies this color transform to an `Rgba` color with Flash `[0, 255]` clamping.
    #[inline]
    pub fn apply(self, color: Rgba) -> Rgba {
        let ch = |c: u8, mult: i16, add: i16| -> u8 {
            let v = ((i32::from(c) * i32::from(mult)) >> 8) + i32::from(add);
            v.clamp(0, 255) as u8
        };
        Rgba {
            r: ch(color.r, self.r_mult, self.r_add),
            g: ch(color.g, self.g_mult, self.g_add),
            b: ch(color.b, self.b_mult, self.b_add),
            a: ch(color.a, self.a_mult, self.a_add),
        }
    }
}

impl Default for ColorTransform {
    #[inline]
    fn default() -> Self {
        Self::IDENTITY
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rgba_hex_roundtrip() {
        let c1: RgbaHex = "#F80".parse().expect("short rgb");
        assert_eq!(c1.0, Rgba::new(0xFF, 0x88, 0x00, 0xFF));
        assert_eq!(c1.to_string(), "#FF8800");

        let c2: RgbaHex = "#12345680".parse().expect("rrggbbaa");
        assert_eq!(c2.0, Rgba::new(0x12, 0x34, 0x56, 0x80));
        assert_eq!(c2.to_string(), "#12345680");

        let json = serde_json::to_string(&c2).expect("serialize hex");
        assert_eq!(json, "\"#12345680\"");
        let back: RgbaHex = serde_json::from_str(&json).expect("deserialize hex");
        assert_eq!(back, c2);

        assert!("FF0000".parse::<RgbaHex>().is_err());
        assert!("#12345".parse::<RgbaHex>().is_err());
        assert!("#中".parse::<RgbaHex>().is_err());
        assert!("#a中".parse::<RgbaHex>().is_err());
        assert!("#中文".parse::<RgbaHex>().is_err());
        assert!("#ab中文".parse::<RgbaHex>().is_err());
    }

    #[test]
    fn color_transform_apply() {
        let cx = ColorTransform {
            r_mult: 128,
            g_mult: 256,
            b_mult: 256,
            a_mult: 256,
            r_add: 10,
            g_add: -50,
            b_add: 100,
            a_add: 0,
        };
        let out = cx.apply(Rgba::new(200, 30, 200, 255));
        assert_eq!(out, Rgba::new(110, 0, 255, 255));
    }
}
