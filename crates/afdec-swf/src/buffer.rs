//! Immutable backing SWF buffer (`RawSwfBuffer`), zero-copy `PayloadSlice`, and lossless `SwfString`.

use crate::codepage::SwfCodepage;
use afdec_core::ByteSpan;
use std::borrow::Cow;
use std::fmt;
use std::sync::Arc;

/// Immutable decompressed SWF payload buffer (starting at logical file offset 8),
/// shared zero-copy via `Arc` across revisions and nested `DefineSprite` sub-tags.
#[derive(Debug, Clone)]
pub struct RawSwfBuffer {
    pub bytes: Arc<[u8]>,
    /// BLAKE3 hash of the uncompressed body bytes (`bytes`).
    pub content_hash: [u8; 32],
}

impl RawSwfBuffer {
    /// Wraps uncompressed SWF body bytes and computes their deterministic BLAKE3 hash.
    pub fn new(bytes: impl Into<Arc<[u8]>>) -> Self {
        let bytes: Arc<[u8]> = bytes.into();
        let content_hash = *blake3::hash(&bytes).as_bytes();
        Self {
            bytes,
            content_hash,
        }
    }

    /// Creates an empty backing buffer (used for newly authored from-scratch SWF containers).
    pub fn empty() -> Self {
        Self::new(Vec::new())
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.bytes
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }
}

/// Zero-copy slice referencing either a [`ByteSpan`] inside [`RawSwfBuffer`] or an owned `Arc<[u8]>`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum PayloadSlice {
    Span(ByteSpan),
    Owned(Arc<[u8]>),
}

impl PayloadSlice {
    #[inline]
    pub const fn from_span(span: ByteSpan) -> Self {
        Self::Span(span)
    }

    #[inline]
    pub fn from_owned(bytes: impl Into<Arc<[u8]>>) -> Self {
        Self::Owned(bytes.into())
    }

    #[inline]
    pub fn empty_owned() -> Self {
        Self::Owned(Arc::from([] as [u8; 0]))
    }

    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::Span(span) => span.len() as usize,
            Self::Owned(buf) => buf.len(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Resolves this slice against the container's backing buffer bytes.
    #[inline]
    pub fn as_slice<'a>(&'a self, raw: &'a [u8]) -> &'a [u8] {
        match self {
            Self::Span(span) => span.slice(raw),
            Self::Owned(buf) => buf,
        }
    }
}

/// Lossless SWF string retaining exact raw bytes (for SWF <= 5 ANSI/Shift-JIS/GBK fidelity)
/// alongside a fast UTF-8 string view.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SwfString {
    /// Raw bytes excluding any trailing `\0` terminator.
    raw: Arc<[u8]>,
    /// UTF-8 view (exact for valid UTF-8, lossy fallback for legacy non-UTF-8 encodings).
    text: Arc<str>,
    /// `true` if terminated by a `\0` byte in the binary stream (`true` for all newly constructed strings).
    terminated: bool,
}

impl SwfString {
    /// Constructs a NUL-terminated `SwfString` from a UTF-8 string slice.
    /// Strips any interior `\0` bytes so authored C-strings cannot corrupt binary tag framing.
    pub fn from_utf8(s: &str) -> Self {
        if s.as_bytes().contains(&0) {
            let clean = s.replace('\0', "");
            Self {
                raw: Arc::from(clean.as_bytes()),
                text: Arc::from(clean),
                terminated: true,
            }
        } else {
            Self {
                raw: Arc::from(s.as_bytes()),
                text: Arc::from(s),
                terminated: true,
            }
        }
    }

    /// Constructs a NUL-terminated `SwfString` encoded for `codepage` when `codepage != Utf8`
    /// (falling back to UTF-8 if `s` contains characters outside `codepage`).
    pub fn encode_for_codepage(s: &str, codepage: SwfCodepage) -> Self {
        let clean: Cow<'_, str> = if s.as_bytes().contains(&0) {
            Cow::Owned(s.replace('\0', ""))
        } else {
            Cow::Borrowed(s)
        };
        let raw_vec = if codepage == SwfCodepage::Utf8 {
            clean.as_bytes().to_vec()
        } else {
            codepage
                .encode_str(&clean)
                .unwrap_or_else(|| clean.as_bytes().to_vec())
        };
        Self {
            raw: Arc::from(raw_vec),
            text: Arc::from(clean.as_ref()),
            terminated: true,
        }
    }

    /// Constructs a `SwfString` from raw undecoded bytes (excluding the trailing `\0`).
    pub fn from_raw_bytes(bytes: &[u8], terminated: bool) -> Self {
        let text: Arc<str> = match std::str::from_utf8(bytes) {
            Ok(valid) => Arc::from(valid),
            Err(_) => Arc::from(String::from_utf8_lossy(bytes).into_owned()),
        };
        Self {
            raw: Arc::from(bytes),
            text,
            terminated,
        }
    }

    /// Constructs a `SwfString` from raw bytes using `codepage` to decode the UTF-8 display view.
    pub fn from_raw_with_codepage(bytes: &[u8], terminated: bool, codepage: SwfCodepage) -> Self {
        let text: Arc<str> = Arc::from(codepage.decode_display(bytes));
        Self {
            raw: Arc::from(bytes),
            text,
            terminated,
        }
    }

    /// Decodes this string's raw bytes using `codepage` (borrowing `self.text` zero-copy whenever
    /// the string is already valid UTF-8 and either `codepage == Utf8` or pure ASCII).
    pub fn decoded_with(&self, codepage: SwfCodepage) -> Cow<'_, str> {
        if self.raw.is_ascii() || (codepage == SwfCodepage::Utf8 && self.is_valid_utf8()) {
            Cow::Borrowed(&self.text)
        } else {
            Cow::Owned(codepage.decode_display(&self.raw))
        }
    }

    /// Empty NUL-terminated string.
    pub fn empty() -> Self {
        Self::from_utf8("")
    }

    #[inline]
    pub fn as_str(&self) -> &str {
        &self.text
    }

    #[inline]
    pub fn raw_bytes(&self) -> &[u8] {
        &self.raw
    }

    #[inline]
    pub fn is_valid_utf8(&self) -> bool {
        std::str::from_utf8(&self.raw).is_ok()
    }

    #[inline]
    pub fn is_terminated(&self) -> bool {
        self.terminated
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.raw.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.raw.is_empty()
    }
}

impl Default for SwfString {
    fn default() -> Self {
        Self::empty()
    }
}

impl fmt::Display for SwfString {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.text)
    }
}

impl From<&str> for SwfString {
    fn from(value: &str) -> Self {
        Self::from_utf8(value)
    }
}

impl From<String> for SwfString {
    fn from(value: String) -> Self {
        if value.as_bytes().contains(&0) {
            Self::from_utf8(&value)
        } else {
            Self {
                raw: Arc::from(value.as_bytes()),
                text: Arc::from(value),
                terminated: true,
            }
        }
    }
}
