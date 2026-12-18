//! Lossless `Avm1String` preserving exact wire bytes (including SWF <= 5 legacy GBK/Shift-JIS
//! encodings and commercial protector control-character identifiers) alongside a fast UTF-8 view.

use std::cmp::Ordering;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

/// Lossless AVM1 string retaining exact raw wire bytes (excluding trailing `\0`).
#[derive(Debug, Clone)]
pub struct Avm1String {
    raw: Arc<[u8]>,
    text: Arc<str>,
}

impl Avm1String {
    /// Constructs an `Avm1String` from a valid UTF-8 string slice.
    pub fn from_utf8(s: &str) -> Self {
        Self {
            raw: Arc::from(s.as_bytes()),
            text: Arc::from(s),
        }
    }

    /// Constructs an `Avm1String` from raw undecoded wire bytes (excluding trailing `\0`).
    pub fn from_raw_bytes(bytes: &[u8]) -> Self {
        let text: Arc<str> = match std::str::from_utf8(bytes) {
            Ok(valid) => Arc::from(valid),
            Err(_) => Arc::from(String::from_utf8_lossy(bytes).into_owned()),
        };
        Self {
            raw: Arc::from(bytes),
            text,
        }
    }

    /// Empty string.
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
    pub fn byte_len(&self) -> usize {
        self.raw.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.raw.is_empty()
    }

    #[inline]
    pub fn is_valid_utf8(&self) -> bool {
        std::str::from_utf8(&self.raw).is_ok()
    }

    #[inline]
    pub fn contains_interior_nul(&self) -> bool {
        self.raw.contains(&0)
    }

    /// Returns `true` if this string looks like a commercial obfuscator synthetic control
    /// identifier (short, non-empty, contains ASCII control bytes `0x01..=0x1F`).
    #[inline]
    pub fn is_obfuscator_control_ident(&self) -> bool {
        !self.raw.is_empty()
            && self.raw.len() <= 6
            && self.raw.iter().all(|&b| b > 0 && b < 0x20)
    }
}

impl Default for Avm1String {
    fn default() -> Self {
        Self::empty()
    }
}

impl PartialEq for Avm1String {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.raw.as_ref() == other.raw.as_ref()
    }
}

impl Eq for Avm1String {}

impl PartialOrd for Avm1String {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Avm1String {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.raw.as_ref().cmp(other.raw.as_ref())
    }
}

impl Hash for Avm1String {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.raw.as_ref().hash(state);
    }
}

impl fmt::Display for Avm1String {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.text)
    }
}

impl From<&str> for Avm1String {
    fn from(value: &str) -> Self {
        Self::from_utf8(value)
    }
}

impl From<String> for Avm1String {
    fn from(value: String) -> Self {
        Self {
            raw: Arc::from(value.as_bytes()),
            text: Arc::from(value),
        }
    }
}

impl From<Vec<u8>> for Avm1String {
    fn from(value: Vec<u8>) -> Self {
        Self::from_raw_bytes(&value)
    }
}
