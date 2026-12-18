//! SWF version-aware AVM1 semantics (`swf_version <= 6` vs `swf_version >= 7`).
//!
//! Accurately models Flash Player AVM1 differences across SWF versions:
//! - Case-insensitive (`<= 6`) vs case-sensitive (`>= 7`) identifier/property/variable lookup;
//! - `undefined` numeric coercion (`0.0` in `<= 6` vs `NaN` in `>= 7`);
//! - `undefined` string coercion (`""` in `<= 6` vs `"undefined"` in `>= 7`);
//! - String-to-boolean coercion (numeric non-zero in `<= 6` vs non-empty string in `>= 7`);
//! - `ActionAdd2`, `ActionEquals2`, `ActionLess2` version-dependent evaluation.

use crate::string::Avm1String;

/// Encapsulates SWF version-specific AVM1 evaluation and identifier-matching rules.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SwfVersionRules {
    pub swf_version: u8,
}

/// Scalar constant value evaluated under [`SwfVersionRules`].
#[derive(Debug, Clone, PartialEq)]
pub enum ScalarConst {
    Undefined,
    Null,
    Bool(bool),
    Number(f64),
    String(Avm1String),
}

impl SwfVersionRules {
    #[inline]
    pub const fn new(swf_version: u8) -> Self {
        Self { swf_version }
    }

    /// SWF <= 6 uses case-insensitive variable/property matching; SWF >= 7 is case-sensitive.
    #[inline]
    pub const fn is_case_sensitive(self) -> bool {
        self.swf_version >= 7
    }

    /// Compares two AVM1 identifiers according to SWF version case-folding rules.
    #[inline]
    pub fn ident_eq(self, a: &Avm1String, b: &Avm1String) -> bool {
        if self.is_case_sensitive() {
            a.raw_bytes() == b.raw_bytes()
        } else {
            a.raw_bytes().eq_ignore_ascii_case(b.raw_bytes())
        }
    }

    /// Produces a canonical lookup key for identifier maps under this SWF version.
    pub fn fold_ident_key(self, s: &Avm1String) -> Vec<u8> {
        if self.is_case_sensitive() {
            s.raw_bytes().to_vec()
        } else {
            s.raw_bytes().to_ascii_lowercase()
        }
    }

    /// Numeric coercion of `undefined`: `0.0` in SWF <= 6, `NaN` in SWF >= 7.
    #[inline]
    pub const fn undef_to_number(self) -> f64 {
        if self.swf_version <= 6 {
            0.0
        } else {
            f64::NAN
        }
    }

    /// String coercion of `undefined`: `""` in SWF <= 6, `"undefined"` in SWF >= 7.
    #[inline]
    pub const fn undef_to_string(self) -> &'static str {
        if self.swf_version <= 6 {
            ""
        } else {
            "undefined"
        }
    }

    /// Parses an AVM1 string into an IEEE-754 `f64` (empty string -> `0.0` in SWF <= 4, `NaN` in >= 5).
    pub fn string_to_number(self, s: &Avm1String) -> f64 {
        let trimmed = s.as_str().trim();
        if trimmed.is_empty() {
            return if self.swf_version <= 4 { 0.0 } else { f64::NAN };
        }
        if let Some(hex) = trimmed
            .strip_prefix("0x")
            .or_else(|| trimmed.strip_prefix("0X"))
        {
            if let Ok(v) = i64::from_str_radix(hex, 16) {
                return v as f64;
            }
        }
        trimmed.parse::<f64>().unwrap_or(f64::NAN)
    }

    /// Coerces an AVM1 string to boolean:
    /// - SWF >= 7: non-empty string (`!s.is_empty()`);
    /// - SWF <= 6: numeric value is non-zero and not `NaN`.
    pub fn string_to_bool(self, s: &Avm1String) -> bool {
        if self.swf_version >= 7 {
            !s.is_empty()
        } else {
            let n = self.string_to_number(s);
            n != 0.0 && !n.is_nan()
        }
    }

    /// Coerces a scalar constant to boolean under this SWF version.
    pub fn to_bool(self, v: &ScalarConst) -> bool {
        match v {
            ScalarConst::Undefined | ScalarConst::Null => false,
            ScalarConst::Bool(b) => *b,
            ScalarConst::Number(n) => *n != 0.0 && !n.is_nan(),
            ScalarConst::String(s) => self.string_to_bool(s),
        }
    }

    /// Coerces a scalar constant to IEEE-754 `f64` under this SWF version.
    pub fn to_number(self, v: &ScalarConst) -> f64 {
        match v {
            ScalarConst::Undefined => self.undef_to_number(),
            ScalarConst::Null => {
                if self.swf_version <= 6 {
                    0.0
                } else {
                    f64::NAN
                }
            }
            ScalarConst::Bool(b) => {
                if *b {
                    1.0
                } else {
                    0.0
                }
            }
            ScalarConst::Number(n) => *n,
            ScalarConst::String(s) => self.string_to_number(s),
        }
    }

    /// Coerces a scalar constant to `Avm1String` under this SWF version.
    pub fn to_string(self, v: &ScalarConst) -> Avm1String {
        match v {
            ScalarConst::Undefined => Avm1String::from_utf8(self.undef_to_string()),
            ScalarConst::Null => Avm1String::from_utf8("null"),
            ScalarConst::Bool(b) => Avm1String::from_utf8(if *b { "true" } else { "false" }),
            ScalarConst::Number(n) => {
                if n.is_nan() {
                    Avm1String::from_utf8("NaN")
                } else if n.is_infinite() {
                    Avm1String::from_utf8(if *n > 0.0 { "Infinity" } else { "-Infinity" })
                } else if *n == 0.0 {
                    Avm1String::from_utf8("0")
                } else if n.fract() == 0.0 && n.abs() < 9_007_199_254_740_992.0 {
                    Avm1String::from(format!("{}", *n as i64))
                } else {
                    Avm1String::from(format!("{n}"))
                }
            }
            ScalarConst::String(s) => s.clone(),
        }
    }

    /// Evaluates SWF 5+ `ActionAdd2` (`+`) with version-exact string/number coercion.
    pub fn eval_add2(self, lhs: &ScalarConst, rhs: &ScalarConst) -> ScalarConst {
        if matches!(lhs, ScalarConst::String(_)) || matches!(rhs, ScalarConst::String(_)) {
            let ls = self.to_string(lhs);
            let rs = self.to_string(rhs);
            let mut out = Vec::with_capacity(ls.byte_len() + rs.byte_len());
            out.extend_from_slice(ls.raw_bytes());
            out.extend_from_slice(rs.raw_bytes());
            ScalarConst::String(Avm1String::from_raw_bytes(&out))
        } else {
            ScalarConst::Number(self.to_number(lhs) + self.to_number(rhs))
        }
    }

    /// Evaluates SWF 5+ `ActionEquals2` (`==`) on scalar constants.
    pub fn eval_equals2(self, lhs: &ScalarConst, rhs: &ScalarConst) -> bool {
        match (lhs, rhs) {
            (ScalarConst::Undefined, ScalarConst::Undefined)
            | (ScalarConst::Null, ScalarConst::Null)
            | (ScalarConst::Undefined, ScalarConst::Null)
            | (ScalarConst::Null, ScalarConst::Undefined) => true,
            (ScalarConst::String(a), ScalarConst::String(b)) => {
                if self.swf_version <= 5 {
                    a.raw_bytes().eq_ignore_ascii_case(b.raw_bytes())
                } else {
                    a.raw_bytes() == b.raw_bytes()
                }
            }
            (ScalarConst::Bool(a), ScalarConst::Bool(b)) => a == b,
            (ScalarConst::Number(a), ScalarConst::Number(b)) => a == b,
            (ScalarConst::Undefined | ScalarConst::Null, _)
            | (_, ScalarConst::Undefined | ScalarConst::Null) => false,
            _ => self.to_number(lhs) == self.to_number(rhs),
        }
    }

    /// Evaluates SWF 6+ `ActionStrictEquals` (`===`) on scalar constants.
    pub fn eval_strict_equals(self, lhs: &ScalarConst, rhs: &ScalarConst) -> bool {
        match (lhs, rhs) {
            (ScalarConst::Undefined, ScalarConst::Undefined)
            | (ScalarConst::Null, ScalarConst::Null) => true,
            (ScalarConst::Bool(a), ScalarConst::Bool(b)) => a == b,
            (ScalarConst::Number(a), ScalarConst::Number(b)) => a == b,
            (ScalarConst::String(a), ScalarConst::String(b)) => a.raw_bytes() == b.raw_bytes(),
            _ => false,
        }
    }

    /// Evaluates SWF 5+ `ActionLess2` (`<`) returning `ScalarConst::Bool` or `ScalarConst::Undefined`.
    pub fn eval_less2(self, lhs: &ScalarConst, rhs: &ScalarConst) -> ScalarConst {
        match (lhs, rhs) {
            (ScalarConst::String(a), ScalarConst::String(b)) => {
                ScalarConst::Bool(a.raw_bytes() < b.raw_bytes())
            }
            _ => {
                let a = self.to_number(lhs);
                let b = self.to_number(rhs);
                if a.is_nan() || b.is_nan() {
                    ScalarConst::Undefined
                } else {
                    ScalarConst::Bool(a < b)
                }
            }
        }
    }
}
