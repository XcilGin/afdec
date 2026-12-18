//! Byte spans into immutable binary buffers, UTF-8 char-boundary helpers, and 1-based Unicode
//! line/column mapping (`LineColIndex`) for diagnostics and code search anchors.

use schemars::JsonSchema;
use serde::{Deserialize, Deserializer, Serialize};
use std::fmt;

/// Half-open byte interval `[start, end)` into an immutable byte buffer (such as `RawSwfBuffer`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, JsonSchema)]
pub struct ByteSpan {
    pub start: u32,
    pub end: u32,
}

impl<'de> Deserialize<'de> for ByteSpan {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct WireByteSpan {
            start: u32,
            end: u32,
        }
        let w = WireByteSpan::deserialize(deserializer)?;
        if w.start > w.end {
            return Err(serde::de::Error::custom(format!(
                "invalid ByteSpan: start ({}) > end ({})",
                w.start, w.end
            )));
        }
        Ok(Self {
            start: w.start,
            end: w.end,
        })
    }
}

impl ByteSpan {
    /// Empty span at offset 0.
    pub const EMPTY: Self = Self { start: 0, end: 0 };

    /// Creates a new `[start, end)` span.
    ///
    /// # Panics
    /// Panics if `start > end`.
    #[inline]
    pub const fn new(start: u32, end: u32) -> Self {
        assert!(start <= end, "ByteSpan start must be <= end");
        Self { start, end }
    }

    /// Checked constructor returning `None` if `start > end`.
    #[inline]
    pub const fn try_new(start: u32, end: u32) -> Option<Self> {
        if start <= end {
            Some(Self { start, end })
        } else {
            None
        }
    }

    /// Length of the span in bytes (saturating to 0 if ever constructed unchecked).
    #[inline]
    pub const fn len(&self) -> u32 {
        self.end.saturating_sub(self.start)
    }

    /// Returns `true` if `start >= end`.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.start >= self.end
    }

    /// Returns `true` if `offset` lies within `[start, end)`.
    #[inline]
    pub const fn contains_offset(&self, offset: u32) -> bool {
        offset >= self.start && offset < self.end
    }

    /// Returns a sub-span relative to `self.start`, or `None` if out of bounds.
    #[inline]
    pub const fn subspan(&self, rel_start: u32, rel_end: u32) -> Option<Self> {
        if rel_start > rel_end {
            return None;
        }
        let Some(abs_start) = self.start.checked_add(rel_start) else {
            return None;
        };
        let Some(abs_end) = self.start.checked_add(rel_end) else {
            return None;
        };
        if abs_end <= self.end {
            Some(Self {
                start: abs_start,
                end: abs_end,
            })
        } else {
            None
        }
    }

    /// Slices `buf` at `[start as usize .. end as usize]`.
    ///
    /// # Panics
    /// Panics if the span exceeds `buf.len()` or `start > end`.
    #[inline]
    pub fn slice<'a>(&self, buf: &'a [u8]) -> &'a [u8] {
        &buf[self.start as usize..self.end as usize]
    }

    /// Bounds-checked slice into `buf`.
    #[inline]
    pub fn try_slice<'a>(&self, buf: &'a [u8]) -> Option<&'a [u8]> {
        if self.start <= self.end {
            buf.get(self.start as usize..self.end as usize)
        } else {
            None
        }
    }
}

impl fmt::Display for ByteSpan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}..{})", self.start, self.end)
    }
}

/// 1-based line and 1-based Unicode scalar (`char`) column range in a dialect or DSL source text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, JsonSchema)]
pub struct SourceSpan {
    /// 1-based starting line number.
    pub start_line: u32,
    /// 1-based starting Unicode scalar (`char`) column number.
    pub start_column: u32,
    /// 1-based ending line number.
    pub end_line: u32,
    /// 1-based ending Unicode scalar (`char`) column number.
    pub end_column: u32,
    /// Optional 0-based UTF-8 byte interval in the source text.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub byte_range: Option<ByteSpan>,
}

impl SourceSpan {
    /// Creates a new line/column source span without a byte range.
    #[inline]
    pub const fn new(start_line: u32, start_column: u32, end_line: u32, end_column: u32) -> Self {
        Self {
            start_line,
            start_column,
            end_line,
            end_column,
            byte_range: None,
        }
    }

    /// Attaches a byte range to this source span.
    #[inline]
    pub const fn with_byte_range(mut self, range: ByteSpan) -> Self {
        self.byte_range = Some(range);
        self
    }
}

/// Rounds `idx` down to the nearest valid UTF-8 character boundary in `s` (`<= s.len()`).
#[inline]
pub fn floor_char_boundary(s: &str, idx: usize) -> usize {
    let mut i = idx.min(s.len());
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

/// Rounds `idx` up to the nearest valid UTF-8 character boundary in `s` (`<= s.len()`).
#[inline]
pub fn ceil_char_boundary(s: &str, idx: usize) -> usize {
    let mut i = idx.min(s.len());
    while i < s.len() && !s.is_char_boundary(i) {
        i += 1;
    }
    i
}

/// Never-panicking UTF-8 substring slice clamping `[start, end)` to valid character boundaries.
#[inline]
pub fn safe_str_slice(s: &str, start: usize, end: usize) -> &str {
    let lo = floor_char_boundary(s, start);
    let hi = ceil_char_boundary(s, end.max(lo));
    &s[lo..hi]
}

/// Fast $O(\log L)$ UTF-8 byte-offset <-> 1-based `(line, char_column)` mapper.
#[derive(Debug, Clone)]
pub struct LineColIndex {
    line_starts: Vec<usize>,
}

impl LineColIndex {
    /// Indexes newline byte positions in `src` in a single linear pass.
    pub fn new(src: &str) -> Self {
        let mut line_starts = vec![0usize];
        for (i, b) in src.bytes().enumerate() {
            if b == b'\n' {
                line_starts.push(i + 1);
            }
        }
        Self { line_starts }
    }

    /// Total 1-based line count.
    #[inline]
    pub fn line_count(&self) -> u32 {
        self.line_starts.len() as u32
    }

    /// Maps a 0-based UTF-8 `byte_offset` in `src` to 1-based `(line, unicode_char_column)`.
    pub fn byte_to_line_col(&self, src: &str, byte_offset: usize) -> (u32, u32) {
        let clamped = floor_char_boundary(src, byte_offset);
        let line_idx = match self.line_starts.binary_search(&clamped) {
            Ok(exact) => exact,
            Err(ins) => ins.saturating_sub(1),
        };
        let line_start = self.line_starts[line_idx];
        let char_col = src[line_start..clamped].chars().count() as u32 + 1;
        ((line_idx + 1) as u32, char_col)
    }

    /// Returns the raw line text (without trailing `\r`/`\n`) for 1-based `line`.
    pub fn line_str<'a>(&self, src: &'a str, line: u32) -> Option<&'a str> {
        if line == 0 {
            return None;
        }
        let idx = (line - 1) as usize;
        let start = *self.line_starts.get(idx)?;
        let end = self
            .line_starts
            .get(idx + 1)
            .copied()
            .unwrap_or(src.len());
        let raw = &src[start..end];
        Some(raw.trim_end_matches(['\r', '\n']))
    }
}

/// Extracts the 1-based `line` from `src`, trims leading indentation, and returns
/// `(trimmed_line, adjusted_1_based_char_column)` so `column` stays aligned with `snippet`!
pub fn extract_line_with_char_col(src: &str, line: u32, col: u32) -> Option<(String, u32)> {
    if line == 0 {
        return None;
    }
    let raw_line = src.lines().nth((line - 1) as usize)?;
    let trimmed_start = raw_line.trim_start();
    let stripped_bytes = raw_line.len() - trimmed_start.len();
    let stripped_chars = raw_line[..stripped_bytes].chars().count() as u32;
    let adj_col = col.saturating_sub(stripped_chars).max(1);
    let trimmed = trimmed_start.trim_end().to_owned();
    Some((trimmed, adj_col))
}

/// Extracts a compact UTF-8-safe snippet of at most `max_chars` Unicode characters centered
/// around the matched byte interval `[match_start, match_end)` in `src`.
pub fn centered_utf8_snippet(
    src: &str,
    match_start: usize,
    match_end: usize,
    max_chars: usize,
) -> String {
    if max_chars == 0 || src.is_empty() {
        return String::new();
    }
    let lo = floor_char_boundary(src, match_start);
    let hi = ceil_char_boundary(src, match_end.max(lo));

    // Bound byte window before counting chars so multi-MB texts never scan the entire buffer in O(|src|)
    let max_window_bytes = max_chars.saturating_mul(4).max(64);
    let scan_lo = floor_char_boundary(src, lo.saturating_sub(max_window_bytes));
    let scan_hi = ceil_char_boundary(src, hi.saturating_add(max_window_bytes));
    let sub = &src[scan_lo..scan_hi];
    let rel_lo = lo - scan_lo;

    let chars: Vec<(usize, char)> = sub.char_indices().collect();
    if chars.len() <= max_chars && scan_lo == 0 && scan_hi == src.len() {
        return collapse_ws(sub.trim());
    }

    let match_char_idx = chars
        .binary_search_by_key(&rel_lo, |&(b, _)| b)
        .unwrap_or_else(|i| i.saturating_sub(1));
    let half = max_chars / 3;
    let start_c = match_char_idx.saturating_sub(half);
    let end_c = (start_c + max_chars).min(chars.len());
    let start_c = end_c.saturating_sub(max_chars);

    let slice_b_start = chars.get(start_c).map_or(0, |&(b, _)| b);
    let slice_b_end = chars.get(end_c).map_or(sub.len(), |&(b, _)| b);
    let mut out = String::with_capacity(max_chars + 8);
    if scan_lo > 0 || start_c > 0 {
        out.push_str("...");
    }
    out.push_str(&collapse_ws(sub[slice_b_start..slice_b_end].trim()));
    if scan_hi < src.len() || end_c < chars.len() {
        out.push_str("...");
    }
    out
}

fn collapse_ws(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_ws = false;
    for ch in s.chars() {
        if matches!(ch, '\n' | '\r' | '\t') {
            if !prev_ws && !out.is_empty() {
                out.push(' ');
            }
            prev_ws = true;
        } else {
            prev_ws = ch == ' ';
            out.push(ch);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_span_operations_and_deser_guard() {
        let data = b"abcdef";
        let span = ByteSpan::new(1, 5);
        assert_eq!(span.len(), 4);
        assert!(!span.is_empty());
        assert!(span.contains_offset(1));
        assert!(span.contains_offset(4));
        assert!(!span.contains_offset(5));
        assert_eq!(span.slice(data), b"bcde");
        assert_eq!(span.subspan(1, 3), Some(ByteSpan::new(2, 4)));
        assert_eq!(span.subspan(3, 5), None);
        assert_eq!(ByteSpan::try_new(5, 3), None);
        assert_eq!(ByteSpan::new(2, 10).try_slice(data), None);

        let bad_json = r#"{"start": 10, "end": 5}"#;
        assert!(serde_json::from_str::<ByteSpan>(bad_json).is_err());
    }

    #[test]
    fn utf8_line_col_and_centered_snippet() {
        let src = "第一行\n    var 生命值:int = 100;\n第三行";
        let idx = LineColIndex::new(src);
        let pos = src.find("100").expect("100");
        let (line, col) = idx.byte_to_line_col(src, pos);
        assert_eq!(line, 2);
        assert_eq!(col, 19); // 4 spaces + "var " (4) + "生命值" (3) + ":int = " (7) + 1 = 19
        let (snip, adj_col) = extract_line_with_char_col(src, line, col).expect("line");
        assert_eq!(snip, "var 生命值:int = 100;");
        assert_eq!(adj_col, 15);

        let long = format!("{}关键命中词{}", "前缀文字".repeat(60), "后缀文字".repeat(60));
        let m_start = long.find("关键命中词").expect("kw");
        let c_snip = centered_utf8_snippet(&long, m_start, m_start + "关键命中词".len(), 32);
        assert!(c_snip.contains("关键命中词"));
    }
}
