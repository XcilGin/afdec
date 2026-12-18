//! Pure-Rust bidirectional legacy SWF codepage codec (`UTF-8`, `GBK/CP936`, `Big5/CP950`,
//! `Shift-JIS/CP932`, `Windows-1252`) and container codepage auto-detection.
//!
//! Ensures 100% lossless text decoding, search indexing, font glyph mapping, and byte-exact
//! roundtrip recompilation across SWF v1..=v43 without external encoding crates.

use crate::codepage_tables::{
    BIG5_DECODE, BIG5_ENCODE, CP1252_80_9F, GBK_DECODE, GBK_ENCODE, SJIS_DECODE, SJIS_ENCODE,
};

/// Character encoding used by legacy SWF tags (`SWF <= 5`), ANSI/Shift-JIS font tables,
/// or non-UTF-8 CJK metadata in hybrid `SWF 6+` files.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SwfCodepage {
    #[default]
    Utf8,
    Gbk,
    Big5,
    ShiftJis,
    Windows1252,
}

impl SwfCodepage {
    /// Maps an SWF `LANGCODE` (`DefineFont2/3`, `DefineFontInfo2`) to its corresponding legacy codepage.
    #[inline]
    pub const fn from_language_code(lang: u8) -> Option<Self> {
        match lang {
            1 => Some(Self::Windows1252),
            2 => Some(Self::ShiftJis),
            4 => Some(Self::Gbk),
            5 => Some(Self::Big5),
            _ => None,
        }
    }

    /// Canonical lowercase identifier for diagnostics and protocol metadata.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Utf8 => "utf-8",
            Self::Gbk => "gbk",
            Self::Big5 => "big5",
            Self::ShiftJis => "shift-jis",
            Self::Windows1252 => "windows-1252",
        }
    }

    /// Decodes `raw` strictly and returns `Some(utf8)` iff every byte sequence is valid in `self`
    /// AND re-encoding the resulting string with `self.encode_str` reproduces `raw` byte-for-byte.
    pub fn decode_lossless(self, raw: &[u8]) -> Option<String> {
        if raw.is_ascii() {
            return std::str::from_utf8(raw).ok().map(str::to_owned);
        }
        match self {
            Self::Utf8 => std::str::from_utf8(raw).ok().map(str::to_owned),
            Self::Windows1252 => {
                let mut out = String::with_capacity(raw.len() * 2);
                for &b in raw {
                    out.push(decode_cp1252_byte(b));
                }
                (self.encode_str(&out).as_deref() == Some(raw)).then_some(out)
            }
            Self::Gbk | Self::Big5 | Self::ShiftJis => {
                let s = decode_dbcs_strict(self, raw)?;
                (self.encode_str(&s).as_deref() == Some(raw)).then_some(s)
            }
        }
    }

    /// Decodes `raw` for human-readable display and search indexing.
    ///
    /// - Valid ASCII or valid multi-byte UTF-8 is returned directly (handling hybrid SWF 6-8 files
    ///   where UTF-8 strings coexist with legacy GBK/Big5/Shift-JIS font names or labels).
    /// - Otherwise decodes using `self` (replacing any unmapped byte with `U+FFFD`).
    pub fn decode_display(self, raw: &[u8]) -> String {
        if let Ok(valid_utf8) = std::str::from_utf8(raw) {
            if self == Self::Utf8 || has_plausible_multibyte_utf8(raw, valid_utf8) || raw.is_ascii()
            {
                return valid_utf8.to_owned();
            }
        }
        match self {
            Self::Utf8 => String::from_utf8_lossy(raw).into_owned(),
            Self::Windows1252 => raw.iter().map(|&b| decode_cp1252_byte(b)).collect(),
            Self::Gbk | Self::Big5 | Self::ShiftJis => decode_dbcs_lossy(self, raw),
        }
    }

    /// Encodes a UTF-8 string into `self`, returning `None` if any character cannot be represented
    /// in `self`.
    pub fn encode_str(self, s: &str) -> Option<Vec<u8>> {
        if s.is_ascii() {
            return Some(s.as_bytes().to_vec());
        }
        match self {
            Self::Utf8 => Some(s.as_bytes().to_vec()),
            Self::Windows1252 => {
                let mut out = Vec::with_capacity(s.len());
                for ch in s.chars() {
                    out.push(encode_cp1252_char(ch)?);
                }
                Some(out)
            }
            Self::Gbk => encode_dbcs_str(s, GBK_ENCODE),
            Self::Big5 => encode_dbcs_str(s, BIG5_ENCODE),
            Self::ShiftJis => encode_dbcs_str(s, SJIS_ENCODE),
        }
    }

    /// Decodes a 16-bit glyph code entry from `DefineFontInfo` / `DefineFont2` `code_table`.
    ///
    /// When `is_legacy_coded` is `true` (e.g. `FontFlagsShiftJIS`, `FontFlagsANSI`, or `SWF <= 5`
    /// non-Unicode font), interprets `code` in `self` (`<= 0xFF` single-byte or `(hi << 8) | lo`
    /// double-byte) before falling back to Unicode BMP `code`.
    pub fn decode_font_code_u16(self, code: u16, is_legacy_coded: bool) -> Option<char> {
        if code <= 0x7F {
            return char::from_u32(u32::from(code));
        }
        if is_legacy_coded && self != Self::Utf8 {
            match self {
                Self::Windows1252 => {
                    if code <= 0xFF {
                        return Some(decode_cp1252_byte(code as u8));
                    }
                }
                Self::Gbk => {
                    if let Some(ch) = lookup_table(GBK_DECODE, code) {
                        return char::from_u32(u32::from(ch));
                    }
                }
                Self::Big5 => {
                    if let Some(ch) = lookup_table(BIG5_DECODE, code) {
                        return char::from_u32(u32::from(ch));
                    }
                }
                Self::ShiftJis => {
                    if let Some(ch) = lookup_table(SJIS_DECODE, code) {
                        return char::from_u32(u32::from(ch));
                    }
                }
                Self::Utf8 => {}
            }
        }
        char::from_u32(u32::from(code))
    }
}

/// Detects the primary legacy fallback codepage for an SWF movie from font `LANGCODE` hints
/// and raw non-UTF-8 byte samples.
///
/// - For `swf_version <= 5`, returns the highest-scoring legacy codepage (`Gbk`, `Big5`,
///   `ShiftJis`, or `Windows1252` default) so AVM1 & tag strings roundtrip cleanly.
/// - For `swf_version >= 6`, runtime strings are UTF-8, while non-UTF-8 font names / legacy tags
///   use the detected CJK/Latin fallback codepage (`Gbk` default when non-UTF-8 CJK bytes exist,
///   or `Utf8` when all strings are pure UTF-8 and no font language hint is present).
pub fn detect_container_codepage<'a>(
    swf_version: u8,
    language_codes: &[u8],
    shift_jis_flag_seen: bool,
    raw_samples: impl IntoIterator<Item = &'a [u8]>,
) -> SwfCodepage {
    let mut hint: Option<SwfCodepage> = None;
    for &lc in language_codes {
        if let Some(cp) = SwfCodepage::from_language_code(lc) {
            // Prefer CJK language hint over generic Latin(1) when multiple fonts exist.
            if hint.is_none() || hint == Some(SwfCodepage::Windows1252) {
                hint = Some(cp);
            }
        }
    }
    if hint.is_none() && shift_jis_flag_seen {
        hint = Some(SwfCodepage::ShiftJis);
    }

    let mut non_utf8_samples: Vec<&[u8]> = Vec::new();
    let mut non_ascii_samples: Vec<&[u8]> = Vec::new();
    for sample in raw_samples {
        let trimmed = strip_trailing_nuls(sample);
        if trimmed.is_empty() || trimmed.is_ascii() {
            continue;
        }
        non_ascii_samples.push(trimmed);
        if std::str::from_utf8(trimmed).is_err() {
            non_utf8_samples.push(trimmed);
        }
    }

    let target_samples = if !non_utf8_samples.is_empty() {
        &non_utf8_samples
    } else if swf_version <= 5 {
        &non_ascii_samples
    } else {
        return hint.unwrap_or(SwfCodepage::Utf8);
    };

    if target_samples.is_empty() {
        return hint.unwrap_or(if swf_version <= 5 {
            SwfCodepage::Gbk
        } else {
            SwfCodepage::Utf8
        });
    }

    let candidates = [
        SwfCodepage::Gbk,
        SwfCodepage::Big5,
        SwfCodepage::ShiftJis,
        SwfCodepage::Windows1252,
    ];
    let mut best_cp = hint.unwrap_or(SwfCodepage::Gbk);
    let mut best_score = i64::MIN;
    for cp in candidates {
        let mut score = score_samples_for_codepage(cp, target_samples);
        if hint == Some(cp) {
            score += 40;
        }
        if score > best_score {
            best_score = score;
            best_cp = cp;
        }
    }
    best_cp
}

fn strip_trailing_nuls(mut s: &[u8]) -> &[u8] {
    while let Some((&0, head)) = s.split_last() {
        s = head;
    }
    s
}

fn score_samples_for_codepage(cp: SwfCodepage, samples: &[&[u8]]) -> i64 {
    let mut score: i64 = 0;
    for &raw in samples {
        match cp {
            SwfCodepage::Windows1252 => {
                // Only prefer Windows-1252 if bytes look like Western European accented words.
                for &b in raw {
                    if (0xC0..=0xFF).contains(&b) {
                        score += 1;
                    } else if (0x80..0xA0).contains(&b) {
                        score -= 2;
                    }
                }
            }
            SwfCodepage::Gbk | SwfCodepage::Big5 | SwfCodepage::ShiftJis => {
                if let Some(decoded) = decode_dbcs_strict(cp, raw) {
                    score += 8;
                    for ch in decoded.chars() {
                        let u = ch as u32;
                        if (0x4E00..=0x9FFF).contains(&u) {
                            score += 6;
                        } else if (0x3040..=0x30FF).contains(&u) {
                            // Hiragana / Katakana strongly favors Shift-JIS when valid
                            score += if cp == SwfCodepage::ShiftJis { 10 } else { 2 };
                        } else if (0x3000..=0x303F).contains(&u) || (0xFF01..=0xFF60).contains(&u)
                        {
                            score += 4;
                        } else if (0xE000..=0xF8FF).contains(&u) {
                            score -= 8;
                        }
                    }
                } else {
                    score -= 12;
                }
            }
            SwfCodepage::Utf8 => {}
        }
    }
    score
}

fn has_plausible_multibyte_utf8(raw: &[u8], s: &str) -> bool {
    if raw.len() == s.chars().count() {
        return false;
    }
    s.chars().all(|c| !matches!(c as u32, 0x80..=0x9F))
}

#[inline]
fn lookup_table(table: &[(u16, u16)], key: u16) -> Option<u16> {
    table
        .binary_search_by_key(&key, |&(k, _)| k)
        .ok()
        .map(|idx| table[idx].1)
}

#[inline]
fn decode_cp1252_byte(b: u8) -> char {
    if b < 0x80 || b >= 0xA0 {
        char::from(b)
    } else {
        char::from_u32(u32::from(CP1252_80_9F[usize::from(b - 0x80)])).unwrap_or('\u{FFFD}')
    }
}

#[inline]
fn encode_cp1252_char(ch: char) -> Option<u8> {
    let u = ch as u32;
    if u < 0x80 || (0xA0..=0xFF).contains(&u) {
        return Some(u as u8);
    }
    let u16_val = u16::try_from(u).ok()?;
    for (idx, &mapped) in CP1252_80_9F.iter().enumerate() {
        if mapped == u16_val {
            return Some(0x80 + idx as u8);
        }
    }
    None
}

fn decode_dbcs_strict(cp: SwfCodepage, raw: &[u8]) -> Option<String> {
    let table = match cp {
        SwfCodepage::Gbk => GBK_DECODE,
        SwfCodepage::Big5 => BIG5_DECODE,
        SwfCodepage::ShiftJis => SJIS_DECODE,
        _ => return None,
    };
    let mut out = String::with_capacity(raw.len() * 2);
    let mut i = 0;
    while i < raw.len() {
        let b0 = raw[i];
        if b0 < 0x80 {
            out.push(char::from(b0));
            i += 1;
            continue;
        }
        if cp == SwfCodepage::ShiftJis && (0xA1..=0xDF).contains(&b0) {
            let u = lookup_table(table, u16::from(b0))?;
            out.push(char::from_u32(u32::from(u))?);
            i += 1;
            continue;
        }
        if i + 1 >= raw.len() {
            return None;
        }
        let b1 = raw[i + 1];
        let code = (u16::from(b0) << 8) | u16::from(b1);
        let u = lookup_table(table, code)?;
        out.push(char::from_u32(u32::from(u))?);
        i += 2;
    }
    Some(out)
}

fn decode_dbcs_lossy(cp: SwfCodepage, raw: &[u8]) -> String {
    let table = match cp {
        SwfCodepage::Gbk => GBK_DECODE,
        SwfCodepage::Big5 => BIG5_DECODE,
        SwfCodepage::ShiftJis => SJIS_DECODE,
        _ => return String::from_utf8_lossy(raw).into_owned(),
    };
    let mut out = String::with_capacity(raw.len() * 2);
    let mut i = 0;
    while i < raw.len() {
        let b0 = raw[i];
        if b0 < 0x80 {
            out.push(char::from(b0));
            i += 1;
            continue;
        }
        if cp == SwfCodepage::ShiftJis && (0xA1..=0xDF).contains(&b0) {
            if let Some(ch) = lookup_table(table, u16::from(b0)).and_then(|u| char::from_u32(u.into()))
            {
                out.push(ch);
            } else {
                out.push('\u{FFFD}');
            }
            i += 1;
            continue;
        }
        if i + 1 < raw.len() {
            let code = (u16::from(b0) << 8) | u16::from(raw[i + 1]);
            if let Some(ch) = lookup_table(table, code).and_then(|u| char::from_u32(u.into())) {
                out.push(ch);
                i += 2;
                continue;
            }
        }
        out.push('\u{FFFD}');
        i += 1;
    }
    out
}

fn encode_dbcs_str(s: &str, table: &[(u16, u16)]) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(s.len());
    for ch in s.chars() {
        let u = ch as u32;
        if u < 0x80 {
            out.push(u as u8);
            continue;
        }
        let key = u16::try_from(u).ok()?;
        let code = lookup_table(table, key)?;
        if code <= 0xFF {
            out.push(code as u8);
        } else {
            out.push((code >> 8) as u8);
            out.push((code & 0xFF) as u8);
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gbk_big5_sjis_cp1252_lossless_roundtrips() {
        for (cp, text) in [
            (SwfCodepage::Gbk, "开始游戏：金庸群侠传3加强版_Level1!"),
            (SwfCodepage::Big5, "開始遊戲：金庸群俠傳3加強版_Level1!"),
            (SwfCodepage::ShiftJis, "ゲーム開始：ｶﾀｶﾅと漢字123!"),
            (SwfCodepage::Windows1252, "Café €100 — naïve résumé"),
            (SwfCodepage::Utf8, "全集字符🚀UTF-8無損往返"),
        ] {
            let raw = cp.encode_str(text).expect("encode_str");
            let back = cp.decode_lossless(&raw).expect("decode_lossless");
            assert_eq!(back, text);
            assert_eq!(cp.decode_display(&raw), text);
        }

        // Truncated lead byte must NOT pass decode_lossless
        assert!(SwfCodepage::Gbk.decode_lossless(&[0xBF]).is_none());
        // Unencodable emoji in GBK returns None
        assert!(SwfCodepage::Gbk.encode_str("🚀").is_none());
    }

    #[test]
    fn detect_codepage_from_samples_and_font_codes() {
        let gbk_bytes = SwfCodepage::Gbk.encode_str("宋体").unwrap();
        let sjis_bytes = SwfCodepage::ShiftJis.encode_str("ＭＳ ゴシック").unwrap();

        assert_eq!(
            detect_container_codepage(5, &[], false, [gbk_bytes.as_slice()]),
            SwfCodepage::Gbk
        );
        assert_eq!(
            detect_container_codepage(5, &[], true, [sjis_bytes.as_slice()]),
            SwfCodepage::ShiftJis
        );

        let code = (u16::from(gbk_bytes[0]) << 8) | u16::from(gbk_bytes[1]);
        assert_eq!(
            SwfCodepage::Gbk.decode_font_code_u16(code, true),
            Some('宋')
        );
    }
}
