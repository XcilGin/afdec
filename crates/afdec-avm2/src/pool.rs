//! AVM2 7-table Append-Only Copy-on-Write `ConstantPool`, lossless CESU-8/WTF-8 `AbcString`,
//! all 7 `NamespaceKind` variants, all 11 `MultinameInfo` variants (including nested `TypeName`),
//! and optional reachability Mark-and-Sweep GC compaction (`compact_pools: true`).

use crate::error::AbcError;
use crate::io::{AbcReader, AbcWriter, U30_MAX};
use rustc_hash::FxHashMap;
use smallvec::SmallVec;
use std::borrow::Borrow;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, OnceLock};

// ============================================================================
// Lossless AbcString (UTF-8 / CESU-8 / WTF-8 / Wild Obfuscator Bytes)
// ============================================================================

/// Lossless AVM2 constant pool string retaining exact wire bytes alongside a CESU-8/WTF-8
/// tolerant UTF-8 view.
///
/// Equality and hashing operate **strictly on `raw_bytes()`** so distinct wild/non-UTF-8
/// obfuscator byte sequences never collide on `U+FFFD`.
#[derive(Debug, Clone)]
pub struct AbcString {
    raw: Arc<[u8]>,
    text: Arc<str>,
}

impl AbcString {
    /// Creates an `AbcString` from a valid UTF-8 string slice.
    pub fn from_utf8(s: &str) -> Self {
        Self {
            raw: Arc::from(s.as_bytes()),
            text: Arc::from(s),
        }
    }

    /// Creates an `AbcString` from raw wire bytes, preserving exact bytes while decoding
    /// CESU-8 / WTF-8 surrogate pairs cleanly for the display `str` view.
    pub fn from_raw_bytes(bytes: &[u8]) -> Self {
        let text: Arc<str> = match std::str::from_utf8(bytes) {
            Ok(valid) => Arc::from(valid),
            Err(_) => Arc::from(decode_cesu8_lossy(bytes)),
        };
        Self {
            raw: Arc::from(bytes),
            text,
        }
    }

    /// Returns the exact raw wire bytes.
    #[inline]
    pub fn raw_bytes(&self) -> &[u8] {
        &self.raw
    }

    /// Returns the decoded UTF-8 view (exact for UTF-8 and CESU-8 surrogate pairs, lossy `\u{FFFD}`
    /// fallback for unpaired surrogates or invalid wild bytes).
    #[inline]
    pub fn as_str(&self) -> &str {
        &self.text
    }

    /// Returns `true` if `raw_bytes()` is strictly valid UTF-8.
    #[inline]
    pub fn is_valid_utf8(&self) -> bool {
        std::str::from_utf8(&self.raw).is_ok()
    }

    #[inline]
    pub fn byte_len(&self) -> usize {
        self.raw.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.raw.is_empty()
    }
}

impl PartialEq for AbcString {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.raw == other.raw
    }
}

impl Eq for AbcString {}

impl Hash for AbcString {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.raw.hash(state);
    }
}

impl Borrow<[u8]> for AbcString {
    #[inline]
    fn borrow(&self) -> &[u8] {
        &self.raw
    }
}

impl fmt::Display for AbcString {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.text)
    }
}

impl From<&str> for AbcString {
    #[inline]
    fn from(s: &str) -> Self {
        Self::from_utf8(s)
    }
}

impl From<String> for AbcString {
    #[inline]
    fn from(s: String) -> Self {
        Self {
            raw: Arc::from(s.as_bytes()),
            text: Arc::from(s),
        }
    }
}

/// Decodes UTF-8 + 6-byte CESU-8 surrogate pairs into a Rust `String`, replacing unpaired
/// surrogates and invalid bytes with `U+FFFD`.
fn decode_cesu8_lossy(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match std::str::from_utf8(&bytes[i..]) {
            Ok(valid) => {
                out.push_str(valid);
                break;
            }
            Err(err) => {
                let valid_len = err.valid_up_to();
                if valid_len > 0 {
                    // SAFETY: guaranteed valid UTF-8 by `Utf8Error::valid_up_to`.
                    if let Ok(valid) = std::str::from_utf8(&bytes[i..i + valid_len]) {
                        out.push_str(valid);
                    }
                    i += valid_len;
                }
                // Check for 6-byte CESU-8 / WTF-8 surrogate pair:
                // High surrogate: ED [A0..=AF] [80..=BF]
                // Low surrogate:  ED [B0..=BF] [80..=BF]
                if i + 6 <= bytes.len()
                    && bytes[i] == 0xED
                    && (0xA0..=0xAF).contains(&bytes[i + 1])
                    && (0x80..=0xBF).contains(&bytes[i + 2])
                    && bytes[i + 3] == 0xED
                    && (0xB0..=0xBF).contains(&bytes[i + 4])
                    && (0x80..=0xBF).contains(&bytes[i + 5])
                {
                    let hi = (0x0D << 12)
                        | ((u32::from(bytes[i + 1]) & 0x3F) << 6)
                        | (u32::from(bytes[i + 2]) & 0x3F);
                    let lo = (0x0D << 12)
                        | ((u32::from(bytes[i + 4]) & 0x3F) << 6)
                        | (u32::from(bytes[i + 5]) & 0x3F);
                    let scalar = 0x1_0000 + (((hi - 0xD800) << 10) | (lo - 0xDC00));
                    out.push(char::from_u32(scalar).unwrap_or('\u{FFFD}'));
                    i += 6;
                } else if i + 3 <= bytes.len()
                    && bytes[i] == 0xED
                    && (0xA0..=0xBF).contains(&bytes[i + 1])
                    && (0x80..=0xBF).contains(&bytes[i + 2])
                {
                    // Lone 3-byte CESU-8 surrogate
                    out.push('\u{FFFD}');
                    i += 3;
                } else {
                    out.push('\u{FFFD}');
                    i += err.error_len().unwrap_or(1).max(1);
                }
            }
        }
    }
    out
}

// ============================================================================
// ConstantKind, NamespaceKind, NamespaceInfo, NsSet, MultinameInfo
// ============================================================================

/// AVM2 constant kind discriminator used in `MethodInfo` optional defaults and `TraitSlot`/`TraitConst`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ConstantKind {
    Undefined = 0x00,
    Utf8 = 0x01,
    Float = 0x02,
    Int = 0x03,
    Uint = 0x04,
    PrivateNs = 0x05,
    Double = 0x06,
    Namespace = 0x08,
    False = 0x0A,
    True = 0x0B,
    Null = 0x0C,
    PackageNamespace = 0x16,
    PackageInternalNs = 0x17,
    ProtectedNamespace = 0x18,
    ExplicitNamespace = 0x19,
    StaticProtectedNs = 0x1A,
}

impl ConstantKind {
    pub fn from_u8(byte: u8, byte_offset: u32) -> Result<Self, AbcError> {
        match byte {
            0x00 => Ok(Self::Undefined),
            0x01 => Ok(Self::Utf8),
            0x02 => Ok(Self::Float),
            0x03 => Ok(Self::Int),
            0x04 => Ok(Self::Uint),
            0x05 => Ok(Self::PrivateNs),
            0x06 => Ok(Self::Double),
            0x08 => Ok(Self::Namespace),
            0x0A => Ok(Self::False),
            0x0B => Ok(Self::True),
            0x0C => Ok(Self::Null),
            0x16 => Ok(Self::PackageNamespace),
            0x17 => Ok(Self::PackageInternalNs),
            0x18 => Ok(Self::ProtectedNamespace),
            0x19 => Ok(Self::ExplicitNamespace),
            0x1A => Ok(Self::StaticProtectedNs),
            _ => Err(AbcError::InvalidConstantKind {
                byte_offset,
                kind: byte,
            }),
        }
    }

    #[inline]
    pub const fn to_u8(self) -> u8 {
        self as u8
    }
}

/// All 7 AVM2 namespace kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum NamespaceKind {
    PrivateNs = 0x05,
    Namespace = 0x08,
    PackageNamespace = 0x16,
    PackageInternalNs = 0x17,
    ProtectedNamespace = 0x18,
    ExplicitNamespace = 0x19,
    StaticProtectedNs = 0x1A,
}

impl NamespaceKind {
    pub fn from_u8(byte: u8, byte_offset: u32) -> Result<Self, AbcError> {
        match byte {
            0x05 => Ok(Self::PrivateNs),
            0x08 => Ok(Self::Namespace),
            0x16 => Ok(Self::PackageNamespace),
            0x17 => Ok(Self::PackageInternalNs),
            0x18 => Ok(Self::ProtectedNamespace),
            0x19 => Ok(Self::ExplicitNamespace),
            0x1A => Ok(Self::StaticProtectedNs),
            _ => Err(AbcError::InvalidNamespaceKind {
                byte_offset,
                kind: byte,
            }),
        }
    }

    #[inline]
    pub const fn to_u8(self) -> u8 {
        self as u8
    }

    #[inline]
    pub const fn is_private(self) -> bool {
        matches!(self, Self::PrivateNs)
    }
}

/// Entry in the AVM2 `namespace` constant pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NamespaceInfo {
    pub kind: NamespaceKind,
    /// `u30` index into `strings` (`0` = empty/wildcard name).
    pub name: u32,
}

/// Entry in the AVM2 `ns_set` constant pool (ordered list of 1-based `namespace` indices).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct NsSet(pub Arc<[u32]>);

impl NsSet {
    pub fn new(namespaces: impl Into<Arc<[u32]>>) -> Self {
        Self(namespaces.into())
    }

    #[inline]
    pub fn as_slice(&self) -> &[u32] {
        &self.0
    }
}

impl Borrow<[u32]> for NsSet {
    #[inline]
    fn borrow(&self) -> &[u32] {
        &self.0
    }
}

/// All 11 AVM2 `multiname` constant pool discriminants (10 standard kinds + `TypeName` `0x1D`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum MultinameInfo {
    /// `0x07` `CONSTANT_QName`
    QName { ns: u32, name: u32 },
    /// `0x0D` `CONSTANT_QNameA` (XML attribute)
    QNameA { ns: u32, name: u32 },
    /// `0x0F` `CONSTANT_RTQName` (pops 1 runtime namespace from operand stack)
    RTQName { name: u32 },
    /// `0x10` `CONSTANT_RTQNameA` (pops 1 runtime namespace from operand stack)
    RTQNameA { name: u32 },
    /// `0x11` `CONSTANT_RTQNameL` (pops runtime name + runtime namespace = 2 stack values)
    RTQNameL,
    /// `0x12` `CONSTANT_RTQNameLA` (pops runtime name + runtime namespace = 2 stack values)
    RTQNameLA,
    /// `0x09` `CONSTANT_Multiname`
    Multiname { name: u32, ns_set: u32 },
    /// `0x0E` `CONSTANT_MultinameA`
    MultinameA { name: u32, ns_set: u32 },
    /// `0x1B` `CONSTANT_MultinameL` (pops 1 runtime name from operand stack)
    MultinameL { ns_set: u32 },
    /// `0x1C` `CONSTANT_MultinameLA` (pops 1 runtime name from operand stack)
    MultinameLA { ns_set: u32 },
    /// `0x1D` `CONSTANT_TypeName` (generic instantiation, e.g., `Vector.<T>` or nested `Vector.<Vector.<int>>`)
    TypeName {
        qname: u32,
        params: SmallVec<[u32; 1]>,
    },
}

impl MultinameInfo {
    /// Returns the wire tag byte for this multiname kind.
    #[inline]
    pub const fn kind_byte(&self) -> u8 {
        match self {
            Self::QName { .. } => 0x07,
            Self::QNameA { .. } => 0x0D,
            Self::RTQName { .. } => 0x0F,
            Self::RTQNameA { .. } => 0x10,
            Self::RTQNameL => 0x11,
            Self::RTQNameLA => 0x12,
            Self::Multiname { .. } => 0x09,
            Self::MultinameA { .. } => 0x0E,
            Self::MultinameL { .. } => 0x1B,
            Self::MultinameLA { .. } => 0x1C,
            Self::TypeName { .. } => 0x1D,
        }
    }

    /// Number of additional runtime operands popped from the AVM2 operand stack whenever
    /// an instruction uses this multiname (`0`, `1`, or `2`).
    #[inline]
    pub const fn runtime_stack_args(&self) -> u32 {
        match self {
            Self::QName { .. }
            | Self::QNameA { .. }
            | Self::Multiname { .. }
            | Self::MultinameA { .. }
            | Self::TypeName { .. } => 0,
            Self::RTQName { .. }
            | Self::RTQNameA { .. }
            | Self::MultinameL { .. }
            | Self::MultinameLA { .. } => 1,
            Self::RTQNameL | Self::RTQNameLA => 2,
        }
    }

    #[inline]
    pub const fn is_attribute(&self) -> bool {
        matches!(
            self,
            Self::QNameA { .. }
                | Self::RTQNameA { .. }
                | Self::RTQNameLA
                | Self::MultinameA { .. }
                | Self::MultinameLA { .. }
        )
    }

    #[inline]
    pub const fn has_runtime_ns(&self) -> bool {
        matches!(
            self,
            Self::RTQName { .. } | Self::RTQNameA { .. } | Self::RTQNameL | Self::RTQNameLA
        )
    }

    #[inline]
    pub const fn has_runtime_name(&self) -> bool {
        matches!(
            self,
            Self::RTQNameL | Self::RTQNameLA | Self::MultinameL { .. } | Self::MultinameLA { .. }
        )
    }
}

// ============================================================================
// Append-Only Copy-on-Write ConstantPool
// ============================================================================

/// Pool index constants for `empty_counts_as_one`.
const POOL_INT: usize = 0;
const POOL_UINT: usize = 1;
const POOL_DOUBLE: usize = 2;
const POOL_STRING: usize = 3;
const POOL_NS: usize = 4;
const POOL_NS_SET: usize = 5;
const POOL_MULTINAME: usize = 6;

/// Immutable baseline storage shared zero-copy across CoW [`ConstantPool`] clones.
#[derive(Debug)]
struct BasePool {
    ints: Vec<i32>,
    int_lookup: FxHashMap<i32, u32>,
    orig_int_count: u32,

    uints: Vec<u32>,
    uint_lookup: FxHashMap<u32, u32>,
    orig_uint_count: u32,

    /// Raw IEEE-754 little-endian `f64` bit patterns for exact round-trip & `-0.0`/`NaN` fidelity.
    doubles: Vec<u64>,
    double_lookup: FxHashMap<u64, u32>,
    orig_double_count: u32,

    strings: Vec<AbcString>,
    string_lookup: FxHashMap<AbcString, u32>,
    orig_string_count: u32,

    namespaces: Vec<NamespaceInfo>,
    /// Lookup map for **non-private** namespaces only (`PrivateNs` entries are never aliased).
    ns_lookup: FxHashMap<NamespaceInfo, u32>,
    orig_ns_count: u32,

    ns_sets: Vec<NsSet>,
    ns_set_lookup: FxHashMap<NsSet, u32>,
    orig_ns_set_count: u32,

    multinames: Vec<MultinameInfo>,
    multiname_lookup: FxHashMap<MultinameInfo, u32>,
    orig_multiname_count: u32,

    /// Records whether each empty pool (`len == 0`) was encoded on disk as `count = 1` (`true`)
    /// vs `count = 0` (`false`), ensuring 100% byte-identical zero-edit ABC round-trips.
    empty_counts_as_one: [bool; 7],
}

impl BasePool {
    fn empty() -> Self {
        Self {
            ints: Vec::new(),
            int_lookup: FxHashMap::default(),
            orig_int_count: 0,
            uints: Vec::new(),
            uint_lookup: FxHashMap::default(),
            orig_uint_count: 0,
            doubles: Vec::new(),
            double_lookup: FxHashMap::default(),
            orig_double_count: 0,
            strings: Vec::new(),
            string_lookup: FxHashMap::default(),
            orig_string_count: 0,
            namespaces: Vec::new(),
            ns_lookup: FxHashMap::default(),
            orig_ns_count: 0,
            ns_sets: Vec::new(),
            ns_set_lookup: FxHashMap::default(),
            orig_ns_set_count: 0,
            multinames: Vec::new(),
            multiname_lookup: FxHashMap::default(),
            orig_multiname_count: 0,
            empty_counts_as_one: [false; 7],
        }
    }
}

/// Lightweight delta layer holding only newly appended constants beyond [`BasePool`].
///
/// Cloning a [`ConstantPool`] clones `Arc<BasePool>` in $O(1)$ and only copies `AppendOverlay`
/// in $O(|\Delta\text{Pool}|)$ (`0` heap allocations when no constants have been appended yet).
#[derive(Debug, Default, Clone)]
struct AppendOverlay {
    ints: Vec<i32>,
    int_lookup: FxHashMap<i32, u32>,
    ints_slice_cache: OnceLock<Arc<[i32]>>,

    uints: Vec<u32>,
    uint_lookup: FxHashMap<u32, u32>,
    uints_slice_cache: OnceLock<Arc<[u32]>>,

    doubles: Vec<u64>,
    double_lookup: FxHashMap<u64, u32>,
    doubles_slice_cache: OnceLock<Arc<[u64]>>,

    strings: Vec<AbcString>,
    string_lookup: FxHashMap<AbcString, u32>,
    strings_slice_cache: OnceLock<Arc<[AbcString]>>,

    namespaces: Vec<NamespaceInfo>,
    ns_lookup: FxHashMap<NamespaceInfo, u32>,
    namespaces_slice_cache: OnceLock<Arc<[NamespaceInfo]>>,

    ns_sets: Vec<NsSet>,
    ns_set_lookup: FxHashMap<NsSet, u32>,
    ns_sets_slice_cache: OnceLock<Arc<[NsSet]>>,

    multinames: Vec<MultinameInfo>,
    multiname_lookup: FxHashMap<MultinameInfo, u32>,
    multinames_slice_cache: OnceLock<Arc<[MultinameInfo]>>,
}

/// Append-Only Copy-on-Write AVM2 Constant Pool (`Arc<BasePool>` + lightweight `AppendOverlay`).
///
/// Guarantees that existing 1-based indices `[1..=orig_len]` are **never shifted or deleted**
/// during incremental editing; newly interned items deduplicate against `BasePool` first in $O(1)$
/// without cloning baseline storage, and strictly append brand-new constants to `AppendOverlay`.
#[derive(Debug, Clone)]
pub struct ConstantPool {
    base: Arc<BasePool>,
    overlay: AppendOverlay,
}

impl Default for ConstantPool {
    fn default() -> Self {
        Self::new()
    }
}

impl ConstantPool {
    /// Creates an empty `ConstantPool` for newly authored ABC files.
    pub fn new() -> Self {
        Self {
            base: Arc::new(BasePool::empty()),
            overlay: AppendOverlay::default(),
        }
    }

    /// Raw allocation identity of the shared immutable baseline pool (for incremental index stamps).
    #[inline]
    pub(crate) fn base_ptr(&self) -> usize {
        Arc::as_ptr(&self.base) as usize
    }

    /// Parses all 7 AVM2 constant pool tables from `reader` and validates internal cross-pool indices.
    pub fn parse(reader: &mut AbcReader<'_>) -> Result<Self, AbcError> {
        let mut empty_counts_as_one = [false; 7];

        // 1. int_count / ints
        let raw_int_count = reader.read_u30()?;
        empty_counts_as_one[POOL_INT] = raw_int_count == 1;
        let int_len = raw_int_count.saturating_sub(1) as usize;
        let mut ints = Vec::with_capacity(int_len.min(65536));
        let mut int_lookup = FxHashMap::default();
        for i in 0..int_len {
            let val = reader.read_s32()?;
            ints.push(val);
            int_lookup.entry(val).or_insert((i + 1) as u32);
        }

        // 2. uint_count / uints
        let raw_uint_count = reader.read_u30()?;
        empty_counts_as_one[POOL_UINT] = raw_uint_count == 1;
        let uint_len = raw_uint_count.saturating_sub(1) as usize;
        let mut uints = Vec::with_capacity(uint_len.min(65536));
        let mut uint_lookup = FxHashMap::default();
        for i in 0..uint_len {
            let val = reader.read_u32()?;
            uints.push(val);
            uint_lookup.entry(val).or_insert((i + 1) as u32);
        }

        // 3. double_count / doubles
        let raw_double_count = reader.read_u30()?;
        empty_counts_as_one[POOL_DOUBLE] = raw_double_count == 1;
        let double_len = raw_double_count.saturating_sub(1) as usize;
        let mut doubles = Vec::with_capacity(double_len.min(65536));
        let mut double_lookup = FxHashMap::default();
        for i in 0..double_len {
            let bits = reader.read_d64_bits()?;
            doubles.push(bits);
            double_lookup.entry(bits).or_insert((i + 1) as u32);
        }

        // 4. string_count / strings
        let raw_string_count = reader.read_u30()?;
        empty_counts_as_one[POOL_STRING] = raw_string_count == 1;
        let string_len = raw_string_count.saturating_sub(1) as usize;
        let mut strings = Vec::with_capacity(string_len.min(65536));
        let mut string_lookup = FxHashMap::default();
        for i in 0..string_len {
            let byte_len = reader.read_u30()? as usize;
            let raw = reader.read_bytes(byte_len)?;
            let s = AbcString::from_raw_bytes(raw);
            string_lookup.entry(s.clone()).or_insert((i + 1) as u32);
            strings.push(s);
        }

        // 5. namespace_count / namespaces
        let raw_ns_count = reader.read_u30()?;
        empty_counts_as_one[POOL_NS] = raw_ns_count == 1;
        let ns_len = raw_ns_count.saturating_sub(1) as usize;
        let mut namespaces = Vec::with_capacity(ns_len.min(65536));
        let mut ns_lookup = FxHashMap::default();
        for i in 0..ns_len {
            let kind_off = reader.abs_pos();
            let kind = NamespaceKind::from_u8(reader.read_u8()?, kind_off)?;
            let name = reader.read_u30()?;
            if name as usize > strings.len() {
                return Err(AbcError::PoolIndexOutOfBounds {
                    pool: "strings",
                    index: name,
                    len: strings.len() as u32,
                });
            }
            let info = NamespaceInfo { kind, name };
            if !kind.is_private() {
                ns_lookup.entry(info).or_insert((i + 1) as u32);
            }
            namespaces.push(info);
        }

        // 6. ns_set_count / ns_sets
        let raw_ns_set_count = reader.read_u30()?;
        empty_counts_as_one[POOL_NS_SET] = raw_ns_set_count == 1;
        let ns_set_len = raw_ns_set_count.saturating_sub(1) as usize;
        let mut ns_sets = Vec::with_capacity(ns_set_len.min(65536));
        let mut ns_set_lookup = FxHashMap::default();
        for i in 0..ns_set_len {
            let count = reader.read_u30()? as usize;
            let mut items = Vec::with_capacity(count.min(4096));
            for _ in 0..count {
                let ns_idx = reader.read_u30()?;
                if ns_idx == 0 || ns_idx as usize > namespaces.len() {
                    return Err(AbcError::PoolIndexOutOfBounds {
                        pool: "namespaces",
                        index: ns_idx,
                        len: namespaces.len() as u32,
                    });
                }
                items.push(ns_idx);
            }
            let set = NsSet::new(items);
            ns_set_lookup.entry(set.clone()).or_insert((i + 1) as u32);
            ns_sets.push(set);
        }

        // 7. multiname_count / multinames
        let raw_mn_count = reader.read_u30()?;
        empty_counts_as_one[POOL_MULTINAME] = raw_mn_count == 1;
        let mn_len = raw_mn_count.saturating_sub(1) as usize;
        let mut multinames = Vec::with_capacity(mn_len.min(65536));
        let mut multiname_lookup = FxHashMap::default();
        for i in 0..mn_len {
            let kind_off = reader.abs_pos();
            let kind_byte = reader.read_u8()?;
            let mn = match kind_byte {
                0x07 | 0x0D => {
                    let ns = reader.read_u30()?;
                    let name = reader.read_u30()?;
                    if ns as usize > namespaces.len() {
                        return Err(AbcError::PoolIndexOutOfBounds {
                            pool: "namespaces",
                            index: ns,
                            len: namespaces.len() as u32,
                        });
                    }
                    if name as usize > strings.len() {
                        return Err(AbcError::PoolIndexOutOfBounds {
                            pool: "strings",
                            index: name,
                            len: strings.len() as u32,
                        });
                    }
                    if kind_byte == 0x07 {
                        MultinameInfo::QName { ns, name }
                    } else {
                        MultinameInfo::QNameA { ns, name }
                    }
                }
                0x0F | 0x10 => {
                    let name = reader.read_u30()?;
                    if name as usize > strings.len() {
                        return Err(AbcError::PoolIndexOutOfBounds {
                            pool: "strings",
                            index: name,
                            len: strings.len() as u32,
                        });
                    }
                    if kind_byte == 0x0F {
                        MultinameInfo::RTQName { name }
                    } else {
                        MultinameInfo::RTQNameA { name }
                    }
                }
                0x11 => MultinameInfo::RTQNameL,
                0x12 => MultinameInfo::RTQNameLA,
                0x09 | 0x0E => {
                    let name = reader.read_u30()?;
                    let ns_set = reader.read_u30()?;
                    if name as usize > strings.len() {
                        return Err(AbcError::PoolIndexOutOfBounds {
                            pool: "strings",
                            index: name,
                            len: strings.len() as u32,
                        });
                    }
                    if ns_set == 0 || ns_set as usize > ns_sets.len() {
                        return Err(AbcError::PoolIndexOutOfBounds {
                            pool: "ns_sets",
                            index: ns_set,
                            len: ns_sets.len() as u32,
                        });
                    }
                    if kind_byte == 0x09 {
                        MultinameInfo::Multiname { name, ns_set }
                    } else {
                        MultinameInfo::MultinameA { name, ns_set }
                    }
                }
                0x1B | 0x1C => {
                    let ns_set = reader.read_u30()?;
                    if ns_set == 0 || ns_set as usize > ns_sets.len() {
                        return Err(AbcError::PoolIndexOutOfBounds {
                            pool: "ns_sets",
                            index: ns_set,
                            len: ns_sets.len() as u32,
                        });
                    }
                    if kind_byte == 0x1B {
                        MultinameInfo::MultinameL { ns_set }
                    } else {
                        MultinameInfo::MultinameLA { ns_set }
                    }
                }
                0x1D => {
                    let qname = reader.read_u30()?;
                    let param_count = reader.read_u30()? as usize;
                    let mut params = SmallVec::with_capacity(param_count.min(16));
                    for _ in 0..param_count {
                        params.push(reader.read_u30()?);
                    }
                    MultinameInfo::TypeName { qname, params }
                }
                other => {
                    return Err(AbcError::InvalidMultinameKind {
                        byte_offset: kind_off,
                        kind: other,
                    });
                }
            };
            multiname_lookup.entry(mn.clone()).or_insert((i + 1) as u32);
            multinames.push(mn);
        }

        // Deferred validation for TypeName multiname references (supports forward references)
        for mn in &multinames {
            if let MultinameInfo::TypeName { qname, params } = mn {
                if *qname == 0 || *qname as usize > multinames.len() {
                    return Err(AbcError::PoolIndexOutOfBounds {
                        pool: "multinames",
                        index: *qname,
                        len: multinames.len() as u32,
                    });
                }
                for &p in params {
                    if p as usize > multinames.len() {
                        return Err(AbcError::PoolIndexOutOfBounds {
                            pool: "multinames",
                            index: p,
                            len: multinames.len() as u32,
                        });
                    }
                }
            }
        }

        let orig_int_count = ints.len() as u32;
        let orig_uint_count = uints.len() as u32;
        let orig_double_count = doubles.len() as u32;
        let orig_string_count = strings.len() as u32;
        let orig_ns_count = namespaces.len() as u32;
        let orig_ns_set_count = ns_sets.len() as u32;
        let orig_multiname_count = multinames.len() as u32;

        Ok(Self {
            base: Arc::new(BasePool {
                ints,
                int_lookup,
                orig_int_count,
                uints,
                uint_lookup,
                orig_uint_count,
                doubles,
                double_lookup,
                orig_double_count,
                strings,
                string_lookup,
                orig_string_count,
                namespaces,
                ns_lookup,
                orig_ns_count,
                ns_sets,
                ns_set_lookup,
                orig_ns_set_count,
                multinames,
                multiname_lookup,
                orig_multiname_count,
                empty_counts_as_one,
            }),
            overlay: AppendOverlay::default(),
        })
    }

    /// Serializes all 7 constant pool tables into `writer`.
    ///
    /// When `canonical_empty == false`, preserves original `0` vs `1` count encoding for empty pools.
    pub fn write(&self, writer: &mut AbcWriter, canonical_empty: bool) -> Result<(), AbcError> {
        let write_count = |w: &mut AbcWriter, len: usize, pool_idx: usize| -> Result<(), AbcError> {
            let encoded = if len == 0 {
                if !canonical_empty && self.base.empty_counts_as_one[pool_idx] {
                    1u32
                } else {
                    0u32
                }
            } else {
                u32::try_from(len + 1).map_err(|_| AbcError::U30Overflow(u32::MAX))?
            };
            w.write_u30(encoded)
        };

        // 1. ints
        write_count(writer, self.int_len() as usize, POOL_INT)?;
        for v in self.iter_ints() {
            writer.write_s32(v);
        }

        // 2. uints
        write_count(writer, self.uint_len() as usize, POOL_UINT)?;
        for v in self.iter_uints() {
            writer.write_u32(v);
        }

        // 3. doubles
        write_count(writer, self.double_len() as usize, POOL_DOUBLE)?;
        for bits in self.iter_double_bits() {
            writer.write_d64_bits(bits);
        }

        // 4. strings
        write_count(writer, self.string_len() as usize, POOL_STRING)?;
        for s in self.iter_strings() {
            let len = u32::try_from(s.raw.len()).map_err(|_| AbcError::U30Overflow(u32::MAX))?;
            writer.write_u30(len)?;
            writer.write_bytes(&s.raw);
        }

        // 5. namespaces
        write_count(writer, self.namespace_len() as usize, POOL_NS)?;
        for ns in self.iter_namespaces() {
            writer.write_u8(ns.kind.to_u8());
            writer.write_u30(ns.name)?;
        }

        // 6. ns_sets
        write_count(writer, self.ns_set_len() as usize, POOL_NS_SET)?;
        for set in self.iter_ns_sets() {
            let count = u32::try_from(set.0.len()).map_err(|_| AbcError::U30Overflow(u32::MAX))?;
            writer.write_u30(count)?;
            for &ns_idx in set.0.iter() {
                writer.write_u30(ns_idx)?;
            }
        }

        // 7. multinames
        write_count(writer, self.multiname_len() as usize, POOL_MULTINAME)?;
        for mn in self.iter_multinames() {
            writer.write_u8(mn.kind_byte());
            match mn {
                MultinameInfo::QName { ns, name } | MultinameInfo::QNameA { ns, name } => {
                    writer.write_u30(*ns)?;
                    writer.write_u30(*name)?;
                }
                MultinameInfo::RTQName { name } | MultinameInfo::RTQNameA { name } => {
                    writer.write_u30(*name)?;
                }
                MultinameInfo::RTQNameL | MultinameInfo::RTQNameLA => {}
                MultinameInfo::Multiname { name, ns_set }
                | MultinameInfo::MultinameA { name, ns_set } => {
                    writer.write_u30(*name)?;
                    writer.write_u30(*ns_set)?;
                }
                MultinameInfo::MultinameL { ns_set } | MultinameInfo::MultinameLA { ns_set } => {
                    writer.write_u30(*ns_set)?;
                }
                MultinameInfo::TypeName { qname, params } => {
                    writer.write_u30(*qname)?;
                    let pcount =
                        u32::try_from(params.len()).map_err(|_| AbcError::U30Overflow(u32::MAX))?;
                    writer.write_u30(pcount)?;
                    for &p in params {
                        writer.write_u30(p)?;
                    }
                }
            }
        }

        Ok(())
    }

    // ------------------------------------------------------------------------
    // Length & Append-Only Watermark Accessors
    // ------------------------------------------------------------------------

    #[inline]
    pub fn int_len(&self) -> u32 {
        (self.base.ints.len() + self.overlay.ints.len()) as u32
    }
    #[inline]
    pub fn uint_len(&self) -> u32 {
        (self.base.uints.len() + self.overlay.uints.len()) as u32
    }
    #[inline]
    pub fn double_len(&self) -> u32 {
        (self.base.doubles.len() + self.overlay.doubles.len()) as u32
    }
    #[inline]
    pub fn string_len(&self) -> u32 {
        (self.base.strings.len() + self.overlay.strings.len()) as u32
    }
    #[inline]
    pub fn namespace_len(&self) -> u32 {
        (self.base.namespaces.len() + self.overlay.namespaces.len()) as u32
    }
    #[inline]
    pub fn ns_set_len(&self) -> u32 {
        (self.base.ns_sets.len() + self.overlay.ns_sets.len()) as u32
    }
    #[inline]
    pub fn multiname_len(&self) -> u32 {
        (self.base.multinames.len() + self.overlay.multinames.len()) as u32
    }

    #[inline]
    pub fn orig_int_count(&self) -> u32 {
        self.base.orig_int_count
    }
    #[inline]
    pub fn orig_uint_count(&self) -> u32 {
        self.base.orig_uint_count
    }
    #[inline]
    pub fn orig_double_count(&self) -> u32 {
        self.base.orig_double_count
    }
    #[inline]
    pub fn orig_string_count(&self) -> u32 {
        self.base.orig_string_count
    }
    #[inline]
    pub fn orig_ns_count(&self) -> u32 {
        self.base.orig_ns_count
    }
    #[inline]
    pub fn orig_ns_set_count(&self) -> u32 {
        self.base.orig_ns_set_count
    }
    #[inline]
    pub fn orig_multiname_count(&self) -> u32 {
        self.base.orig_multiname_count
    }

    /// Returns `true` if any new entries were appended to any pool beyond its parsed length.
    #[inline]
    pub fn is_appended(&self) -> bool {
        self.int_len() > self.base.orig_int_count
            || self.uint_len() > self.base.orig_uint_count
            || self.double_len() > self.base.orig_double_count
            || self.string_len() > self.base.orig_string_count
            || self.namespace_len() > self.base.orig_ns_count
            || self.ns_set_len() > self.base.orig_ns_set_count
            || self.multiname_len() > self.base.orig_multiname_count
    }

    /// Returns `true` in $O(1)$ without allocation if non-empty string `s` exists in the constant
    /// pool at a 1-based index `<= max_idx`.
    #[inline]
    pub fn has_nonempty_string_within(&self, s: &str, max_idx: u32) -> bool {
        !s.is_empty()
            && max_idx > 0
            && (self
                .base
                .string_lookup
                .get(s.as_bytes())
                .is_some_and(|&i| i <= max_idx)
                || self
                    .overlay
                    .string_lookup
                    .get(s.as_bytes())
                    .is_some_and(|&i| i <= max_idx))
    }

    // ------------------------------------------------------------------------
    // 1-Based Checked Getters ($O(1)$ across BasePool + AppendOverlay)
    // ------------------------------------------------------------------------

    #[inline]
    pub fn get_int(&self, idx: u32) -> Result<i32, AbcError> {
        if idx == 0 {
            return Ok(0);
        }
        let z = (idx - 1) as usize;
        let base_len = self.base.ints.len();
        if z < base_len {
            return Ok(self.base.ints[z]);
        }
        self.overlay
            .ints
            .get(z - base_len)
            .copied()
            .ok_or(AbcError::PoolIndexOutOfBounds {
                pool: "ints",
                index: idx,
                len: self.int_len(),
            })
    }

    #[inline]
    pub fn get_uint(&self, idx: u32) -> Result<u32, AbcError> {
        if idx == 0 {
            return Ok(0);
        }
        let z = (idx - 1) as usize;
        let base_len = self.base.uints.len();
        if z < base_len {
            return Ok(self.base.uints[z]);
        }
        self.overlay
            .uints
            .get(z - base_len)
            .copied()
            .ok_or(AbcError::PoolIndexOutOfBounds {
                pool: "uints",
                index: idx,
                len: self.uint_len(),
            })
    }

    #[inline]
    pub fn get_double_bits(&self, idx: u32) -> Result<u64, AbcError> {
        if idx == 0 {
            return Ok(f64::NAN.to_bits());
        }
        let z = (idx - 1) as usize;
        let base_len = self.base.doubles.len();
        if z < base_len {
            return Ok(self.base.doubles[z]);
        }
        self.overlay
            .doubles
            .get(z - base_len)
            .copied()
            .ok_or(AbcError::PoolIndexOutOfBounds {
                pool: "doubles",
                index: idx,
                len: self.double_len(),
            })
    }

    #[inline]
    pub fn get_double(&self, idx: u32) -> Result<f64, AbcError> {
        Ok(f64::from_bits(self.get_double_bits(idx)?))
    }

    #[inline]
    pub fn get_string(&self, idx: u32) -> Result<Option<&AbcString>, AbcError> {
        if idx == 0 {
            return Ok(None);
        }
        let z = (idx - 1) as usize;
        let base_len = self.base.strings.len();
        if z < base_len {
            return Ok(Some(&self.base.strings[z]));
        }
        self.overlay
            .strings
            .get(z - base_len)
            .map(Some)
            .ok_or(AbcError::PoolIndexOutOfBounds {
                pool: "strings",
                index: idx,
                len: self.string_len(),
            })
    }

    #[inline]
    pub fn get_namespace(&self, idx: u32) -> Result<Option<&NamespaceInfo>, AbcError> {
        if idx == 0 {
            return Ok(None);
        }
        let z = (idx - 1) as usize;
        let base_len = self.base.namespaces.len();
        if z < base_len {
            return Ok(Some(&self.base.namespaces[z]));
        }
        self.overlay
            .namespaces
            .get(z - base_len)
            .map(Some)
            .ok_or(AbcError::PoolIndexOutOfBounds {
                pool: "namespaces",
                index: idx,
                len: self.namespace_len(),
            })
    }

    #[inline]
    pub fn get_ns_set(&self, idx: u32) -> Result<Option<&NsSet>, AbcError> {
        if idx == 0 {
            return Ok(None);
        }
        let z = (idx - 1) as usize;
        let base_len = self.base.ns_sets.len();
        if z < base_len {
            return Ok(Some(&self.base.ns_sets[z]));
        }
        self.overlay
            .ns_sets
            .get(z - base_len)
            .map(Some)
            .ok_or(AbcError::PoolIndexOutOfBounds {
                pool: "ns_sets",
                index: idx,
                len: self.ns_set_len(),
            })
    }

    #[inline]
    pub fn get_multiname(&self, idx: u32) -> Result<Option<&MultinameInfo>, AbcError> {
        if idx == 0 {
            return Ok(None);
        }
        let z = (idx - 1) as usize;
        let base_len = self.base.multinames.len();
        if z < base_len {
            return Ok(Some(&self.base.multinames[z]));
        }
        self.overlay
            .multinames
            .get(z - base_len)
            .map(Some)
            .ok_or(AbcError::PoolIndexOutOfBounds {
                pool: "multinames",
                index: idx,
                len: self.multiname_len(),
            })
    }

    // ------------------------------------------------------------------------
    // Zero-Copy Iterators & Range Iterators (no contiguous slice materialization)
    // ------------------------------------------------------------------------

    #[inline]
    pub fn iter_ints(&self) -> impl Iterator<Item = i32> + '_ {
        self.base
            .ints
            .iter()
            .chain(self.overlay.ints.iter())
            .copied()
    }

    #[inline]
    pub fn iter_uints(&self) -> impl Iterator<Item = u32> + '_ {
        self.base
            .uints
            .iter()
            .chain(self.overlay.uints.iter())
            .copied()
    }

    #[inline]
    pub fn iter_double_bits(&self) -> impl Iterator<Item = u64> + '_ {
        self.base
            .doubles
            .iter()
            .chain(self.overlay.doubles.iter())
            .copied()
    }

    #[inline]
    pub fn iter_strings(&self) -> impl Iterator<Item = &AbcString> + '_ {
        self.base.strings.iter().chain(self.overlay.strings.iter())
    }

    #[inline]
    pub fn iter_namespaces(&self) -> impl Iterator<Item = &NamespaceInfo> + '_ {
        self.base
            .namespaces
            .iter()
            .chain(self.overlay.namespaces.iter())
    }

    #[inline]
    pub fn iter_ns_sets(&self) -> impl Iterator<Item = &NsSet> + '_ {
        self.base.ns_sets.iter().chain(self.overlay.ns_sets.iter())
    }

    #[inline]
    pub fn iter_multinames(&self) -> impl Iterator<Item = &MultinameInfo> + '_ {
        self.base
            .multinames
            .iter()
            .chain(self.overlay.multinames.iter())
    }

    /// Iterates `(1_based_ns_idx, &NamespaceInfo)` starting from `start_1based` (`>= 1`).
    pub fn iter_namespaces_from(
        &self,
        start_1based: u32,
    ) -> impl Iterator<Item = (u32, &NamespaceInfo)> + '_ {
        let start_zero = (start_1based.max(1) - 1) as usize;
        let base_len = self.base.namespaces.len();
        let base_slice = if start_zero < base_len {
            &self.base.namespaces[start_zero..]
        } else {
            &[]
        };
        let ov_start = start_zero.saturating_sub(base_len);
        let ov_slice = if ov_start < self.overlay.namespaces.len() {
            &self.overlay.namespaces[ov_start..]
        } else {
            &[]
        };
        base_slice
            .iter()
            .chain(ov_slice.iter())
            .enumerate()
            .map(move |(off, item)| ((start_zero + off + 1) as u32, item))
    }

    /// Iterates `(1_based_mn_idx, &MultinameInfo)` starting from `start_1based` (`>= 1`).
    pub fn iter_multinames_from(
        &self,
        start_1based: u32,
    ) -> impl Iterator<Item = (u32, &MultinameInfo)> + '_ {
        let start_zero = (start_1based.max(1) - 1) as usize;
        let base_len = self.base.multinames.len();
        let base_slice = if start_zero < base_len {
            &self.base.multinames[start_zero..]
        } else {
            &[]
        };
        let ov_start = start_zero.saturating_sub(base_len);
        let ov_slice = if ov_start < self.overlay.multinames.len() {
            &self.overlay.multinames[ov_start..]
        } else {
            &[]
        };
        base_slice
            .iter()
            .chain(ov_slice.iter())
            .enumerate()
            .map(move |(off, item)| ((start_zero + off + 1) as u32, item))
    }

    /// Slices of stored 1-based entries (`slice[0]` corresponds to pool index `1`).
    ///
    /// Zero-copy `&BasePool` fast path whenever `overlay` for that table is empty; lazily
    /// materializes a cached contiguous slice if called after tail appends.
    #[inline]
    pub fn ints(&self) -> &[i32] {
        if self.overlay.ints.is_empty() {
            &self.base.ints
        } else {
            self.overlay
                .ints_slice_cache
                .get_or_init(|| self.iter_ints().collect::<Vec<_>>().into())
        }
    }

    #[inline]
    pub fn uints(&self) -> &[u32] {
        if self.overlay.uints.is_empty() {
            &self.base.uints
        } else {
            self.overlay
                .uints_slice_cache
                .get_or_init(|| self.iter_uints().collect::<Vec<_>>().into())
        }
    }

    #[inline]
    pub fn double_bits(&self) -> &[u64] {
        if self.overlay.doubles.is_empty() {
            &self.base.doubles
        } else {
            self.overlay
                .doubles_slice_cache
                .get_or_init(|| self.iter_double_bits().collect::<Vec<_>>().into())
        }
    }

    #[inline]
    pub fn strings(&self) -> &[AbcString] {
        if self.overlay.strings.is_empty() {
            &self.base.strings
        } else {
            self.overlay
                .strings_slice_cache
                .get_or_init(|| self.iter_strings().cloned().collect::<Vec<_>>().into())
        }
    }

    #[inline]
    pub fn namespaces(&self) -> &[NamespaceInfo] {
        if self.overlay.namespaces.is_empty() {
            &self.base.namespaces
        } else {
            self.overlay
                .namespaces_slice_cache
                .get_or_init(|| self.iter_namespaces().copied().collect::<Vec<_>>().into())
        }
    }

    #[inline]
    pub fn ns_sets(&self) -> &[NsSet] {
        if self.overlay.ns_sets.is_empty() {
            &self.base.ns_sets
        } else {
            self.overlay
                .ns_sets_slice_cache
                .get_or_init(|| self.iter_ns_sets().cloned().collect::<Vec<_>>().into())
        }
    }

    #[inline]
    pub fn multinames(&self) -> &[MultinameInfo] {
        if self.overlay.multinames.is_empty() {
            &self.base.multinames
        } else {
            self.overlay
                .multinames_slice_cache
                .get_or_init(|| self.iter_multinames().cloned().collect::<Vec<_>>().into())
        }
    }

    // ------------------------------------------------------------------------
    // Read-Only $O(1)$ Fast-Path Lookups (Zero CoW Trigger, Zero Heap Allocation)
    // ------------------------------------------------------------------------

    #[inline]
    pub fn lookup_int(&self, val: i32) -> Option<u32> {
        self.base
            .int_lookup
            .get(&val)
            .or_else(|| self.overlay.int_lookup.get(&val))
            .copied()
    }

    #[inline]
    pub fn lookup_uint(&self, val: u32) -> Option<u32> {
        self.base
            .uint_lookup
            .get(&val)
            .or_else(|| self.overlay.uint_lookup.get(&val))
            .copied()
    }

    #[inline]
    pub fn lookup_double_bits(&self, bits: u64) -> Option<u32> {
        self.base
            .double_lookup
            .get(&bits)
            .or_else(|| self.overlay.double_lookup.get(&bits))
            .copied()
    }

    #[inline]
    pub fn lookup_string_bytes(&self, raw: &[u8]) -> Option<u32> {
        self.base
            .string_lookup
            .get(raw)
            .or_else(|| self.overlay.string_lookup.get(raw))
            .copied()
    }

    #[inline]
    pub fn lookup_string_str(&self, s: &str) -> Option<u32> {
        self.lookup_string_bytes(s.as_bytes())
    }

    #[inline]
    pub fn lookup_string(&self, s: &AbcString) -> Option<u32> {
        self.lookup_string_bytes(s.raw_bytes())
    }

    #[inline]
    pub fn lookup_namespace(&self, ns: NamespaceInfo) -> Option<u32> {
        if ns.kind.is_private() {
            return None;
        }
        self.base
            .ns_lookup
            .get(&ns)
            .or_else(|| self.overlay.ns_lookup.get(&ns))
            .copied()
    }

    #[inline]
    pub fn lookup_ns_set_slice(&self, nss: &[u32]) -> Option<u32> {
        self.base
            .ns_set_lookup
            .get(nss)
            .or_else(|| self.overlay.ns_set_lookup.get(nss))
            .copied()
    }

    #[inline]
    pub fn lookup_ns_set(&self, set: &NsSet) -> Option<u32> {
        self.lookup_ns_set_slice(set.as_slice())
    }

    #[inline]
    pub fn lookup_multiname(&self, mn: &MultinameInfo) -> Option<u32> {
        self.base
            .multiname_lookup
            .get(mn)
            .or_else(|| self.overlay.multiname_lookup.get(mn))
            .copied()
    }

    #[inline]
    pub fn lookup_qname(&self, ns_kind: NamespaceKind, ns_uri: &str, name: &str) -> Option<u32> {
        let uri_idx = self.lookup_string_str(ns_uri)?;
        let ns_idx = self.lookup_namespace(NamespaceInfo {
            kind: ns_kind,
            name: uri_idx,
        })?;
        let name_idx = self.lookup_string_str(name)?;
        self.lookup_multiname(&MultinameInfo::QName {
            ns: ns_idx,
            name: name_idx,
        })
    }

    // ------------------------------------------------------------------------
    // Append-Only Deduplicating Interners (zero index drift on [1..=orig_len])
    // ------------------------------------------------------------------------

    fn next_pool_idx(current_len: usize) -> Result<u32, AbcError> {
        let next = current_len + 1;
        let idx = u32::try_from(next).map_err(|_| AbcError::U30Overflow(u32::MAX))?;
        // Pool count on wire will be `next + 1`, which must fit in u30.
        if idx >= U30_MAX {
            return Err(AbcError::U30Overflow(idx + 1));
        }
        Ok(idx)
    }

    /// Deduplicates `val` against existing entries or appends it to the end of `ints`.
    pub fn intern_int(&mut self, val: i32) -> Result<u32, AbcError> {
        if let Some(idx) = self.lookup_int(val) {
            return Ok(idx);
        }
        let idx = Self::next_pool_idx(self.int_len() as usize)?;
        self.overlay.ints.push(val);
        self.overlay.int_lookup.insert(val, idx);
        self.overlay.ints_slice_cache = OnceLock::new();
        Ok(idx)
    }

    /// Deduplicates `val` against existing entries or appends it to the end of `uints`.
    pub fn intern_uint(&mut self, val: u32) -> Result<u32, AbcError> {
        if let Some(idx) = self.lookup_uint(val) {
            return Ok(idx);
        }
        let idx = Self::next_pool_idx(self.uint_len() as usize)?;
        self.overlay.uints.push(val);
        self.overlay.uint_lookup.insert(val, idx);
        self.overlay.uints_slice_cache = OnceLock::new();
        Ok(idx)
    }

    /// Deduplicates exact IEEE-754 bit pattern `bits` or appends it to `doubles`.
    pub fn intern_double_bits(&mut self, bits: u64) -> Result<u32, AbcError> {
        if let Some(idx) = self.lookup_double_bits(bits) {
            return Ok(idx);
        }
        let idx = Self::next_pool_idx(self.double_len() as usize)?;
        self.overlay.doubles.push(bits);
        self.overlay.double_lookup.insert(bits, idx);
        self.overlay.doubles_slice_cache = OnceLock::new();
        Ok(idx)
    }

    /// Deduplicates `val.to_bits()` or appends it to `doubles`.
    pub fn intern_double(&mut self, val: f64) -> Result<u32, AbcError> {
        self.intern_double_bits(val.to_bits())
    }

    /// Zero-allocation fast path for `&str` when the string already exists in the pool.
    pub fn intern_string_str(&mut self, s: &str) -> Result<u32, AbcError> {
        if let Some(idx) = self.lookup_string_str(s) {
            return Ok(idx);
        }
        let abc_str = AbcString::from_utf8(s);
        let idx = Self::next_pool_idx(self.string_len() as usize)?;
        self.overlay.string_lookup.insert(abc_str.clone(), idx);
        self.overlay.strings.push(abc_str);
        self.overlay.strings_slice_cache = OnceLock::new();
        Ok(idx)
    }

    /// Deduplicates by exact raw bytes or appends `s` to `strings`.
    pub fn intern_string(&mut self, s: impl Into<AbcString>) -> Result<u32, AbcError> {
        let s: AbcString = s.into();
        if let Some(idx) = self.lookup_string(&s) {
            return Ok(idx);
        }
        let idx = Self::next_pool_idx(self.string_len() as usize)?;
        self.overlay.string_lookup.insert(s.clone(), idx);
        self.overlay.strings.push(s);
        self.overlay.strings_slice_cache = OnceLock::new();
        Ok(idx)
    }

    /// Always allocates a brand-new, pointer-distinct `PrivateNs` entry at the tail of `namespaces`.
    pub fn alloc_private_namespace(&mut self, name: u32) -> Result<u32, AbcError> {
        let str_len = self.string_len();
        if name > str_len {
            return Err(AbcError::PoolIndexOutOfBounds {
                pool: "strings",
                index: name,
                len: str_len,
            });
        }
        let idx = Self::next_pool_idx(self.namespace_len() as usize)?;
        self.overlay.namespaces.push(NamespaceInfo {
            kind: NamespaceKind::PrivateNs,
            name,
        });
        self.overlay.namespaces_slice_cache = OnceLock::new();
        Ok(idx)
    }

    /// Interns a namespace. Non-private namespaces deduplicate against existing entries;
    /// `NamespaceKind::PrivateNs` always allocates a distinct tail slot via [`Self::alloc_private_namespace`].
    pub fn intern_namespace(&mut self, ns: NamespaceInfo) -> Result<u32, AbcError> {
        if ns.kind.is_private() {
            return self.alloc_private_namespace(ns.name);
        }
        let str_len = self.string_len();
        if ns.name > str_len {
            return Err(AbcError::PoolIndexOutOfBounds {
                pool: "strings",
                index: ns.name,
                len: str_len,
            });
        }
        if let Some(idx) = self.lookup_namespace(ns) {
            return Ok(idx);
        }
        let idx = Self::next_pool_idx(self.namespace_len() as usize)?;
        self.overlay.namespaces.push(ns);
        self.overlay.ns_lookup.insert(ns, idx);
        self.overlay.namespaces_slice_cache = OnceLock::new();
        Ok(idx)
    }

    /// Zero-allocation fast path for `&[u32]` when the namespace set already exists in the pool.
    pub fn intern_ns_set_slice(&mut self, nss: &[u32]) -> Result<u32, AbcError> {
        let ns_len = self.namespace_len();
        for &ns_idx in nss {
            if ns_idx == 0 || ns_idx > ns_len {
                return Err(AbcError::PoolIndexOutOfBounds {
                    pool: "namespaces",
                    index: ns_idx,
                    len: ns_len,
                });
            }
        }
        if let Some(idx) = self.lookup_ns_set_slice(nss) {
            return Ok(idx);
        }
        self.intern_ns_set_unchecked(NsSet::new(nss))
    }

    /// Deduplicates `set` or appends it to `ns_sets`.
    pub fn intern_ns_set(&mut self, set: NsSet) -> Result<u32, AbcError> {
        let ns_len = self.namespace_len();
        for &ns_idx in set.as_slice() {
            if ns_idx == 0 || ns_idx > ns_len {
                return Err(AbcError::PoolIndexOutOfBounds {
                    pool: "namespaces",
                    index: ns_idx,
                    len: ns_len,
                });
            }
        }
        if let Some(idx) = self.lookup_ns_set(&set) {
            return Ok(idx);
        }
        self.intern_ns_set_unchecked(set)
    }

    fn intern_ns_set_unchecked(&mut self, set: NsSet) -> Result<u32, AbcError> {
        let idx = Self::next_pool_idx(self.ns_set_len() as usize)?;
        self.overlay.ns_set_lookup.insert(set.clone(), idx);
        self.overlay.ns_sets.push(set);
        self.overlay.ns_sets_slice_cache = OnceLock::new();
        Ok(idx)
    }

    /// Deduplicates `mn` or appends it to `multinames`.
    pub fn intern_multiname(&mut self, mn: MultinameInfo) -> Result<u32, AbcError> {
        let ns_len = self.namespace_len();
        let str_len = self.string_len();
        let ns_set_len = self.ns_set_len();
        let mn_len = self.multiname_len();
        match &mn {
            MultinameInfo::QName { ns, name } | MultinameInfo::QNameA { ns, name } => {
                if *ns > ns_len {
                    return Err(AbcError::PoolIndexOutOfBounds {
                        pool: "namespaces",
                        index: *ns,
                        len: ns_len,
                    });
                }
                if *name > str_len {
                    return Err(AbcError::PoolIndexOutOfBounds {
                        pool: "strings",
                        index: *name,
                        len: str_len,
                    });
                }
            }
            MultinameInfo::RTQName { name } | MultinameInfo::RTQNameA { name } => {
                if *name > str_len {
                    return Err(AbcError::PoolIndexOutOfBounds {
                        pool: "strings",
                        index: *name,
                        len: str_len,
                    });
                }
            }
            MultinameInfo::RTQNameL | MultinameInfo::RTQNameLA => {}
            MultinameInfo::Multiname { name, ns_set }
            | MultinameInfo::MultinameA { name, ns_set } => {
                if *name > str_len {
                    return Err(AbcError::PoolIndexOutOfBounds {
                        pool: "strings",
                        index: *name,
                        len: str_len,
                    });
                }
                if *ns_set == 0 || *ns_set > ns_set_len {
                    return Err(AbcError::PoolIndexOutOfBounds {
                        pool: "ns_sets",
                        index: *ns_set,
                        len: ns_set_len,
                    });
                }
            }
            MultinameInfo::MultinameL { ns_set } | MultinameInfo::MultinameLA { ns_set } => {
                if *ns_set == 0 || *ns_set > ns_set_len {
                    return Err(AbcError::PoolIndexOutOfBounds {
                        pool: "ns_sets",
                        index: *ns_set,
                        len: ns_set_len,
                    });
                }
            }
            MultinameInfo::TypeName { qname, params } => {
                if *qname == 0 || *qname > mn_len {
                    return Err(AbcError::PoolIndexOutOfBounds {
                        pool: "multinames",
                        index: *qname,
                        len: mn_len,
                    });
                }
                for &p in params {
                    if p > mn_len {
                        return Err(AbcError::PoolIndexOutOfBounds {
                            pool: "multinames",
                            index: p,
                            len: mn_len,
                        });
                    }
                }
            }
        }
        if let Some(idx) = self.lookup_multiname(&mn) {
            return Ok(idx);
        }
        let idx = Self::next_pool_idx(mn_len as usize)?;
        self.overlay.multiname_lookup.insert(mn.clone(), idx);
        self.overlay.multinames.push(mn);
        self.overlay.multinames_slice_cache = OnceLock::new();
        Ok(idx)
    }

    /// Convenience helper: interns `(ns_kind, ns_uri)` + `name` into a `MultinameInfo::QName`.
    pub fn intern_qname(
        &mut self,
        ns_kind: NamespaceKind,
        ns_uri: &str,
        name: &str,
    ) -> Result<u32, AbcError> {
        let uri_idx = self.intern_string_str(ns_uri)?;
        let ns_idx = self.intern_namespace(NamespaceInfo {
            kind: ns_kind,
            name: uri_idx,
        })?;
        let name_idx = self.intern_string_str(name)?;
        self.intern_multiname(MultinameInfo::QName {
            ns: ns_idx,
            name: name_idx,
        })
    }

    /// Seals an overlay-built pool (whose `base` is empty) into a fresh zero-copy `Arc<BasePool>`.
    fn seal_into_base(&mut self) {
        debug_assert_eq!(self.base.ints.len(), 0);
        let ov = std::mem::take(&mut self.overlay);
        let orig_int_count = ov.ints.len() as u32;
        let orig_uint_count = ov.uints.len() as u32;
        let orig_double_count = ov.doubles.len() as u32;
        let orig_string_count = ov.strings.len() as u32;
        let orig_ns_count = ov.namespaces.len() as u32;
        let orig_ns_set_count = ov.ns_sets.len() as u32;
        let orig_multiname_count = ov.multinames.len() as u32;
        self.base = Arc::new(BasePool {
            ints: ov.ints,
            int_lookup: ov.int_lookup,
            orig_int_count,
            uints: ov.uints,
            uint_lookup: ov.uint_lookup,
            orig_uint_count,
            doubles: ov.doubles,
            double_lookup: ov.double_lookup,
            orig_double_count,
            strings: ov.strings,
            string_lookup: ov.string_lookup,
            orig_string_count,
            namespaces: ov.namespaces,
            ns_lookup: ov.ns_lookup,
            orig_ns_count,
            ns_sets: ov.ns_sets,
            ns_set_lookup: ov.ns_set_lookup,
            orig_ns_set_count,
            multinames: ov.multinames,
            multiname_lookup: ov.multiname_lookup,
            orig_multiname_count,
            empty_counts_as_one: [false; 7],
        });
    }

    /// Builds a compacted `ConstantPool` containing only entries marked in `reach`, plus 7 index
    /// remapping tables (`old_idx -> new_idx`, preserving `0 -> 0` and keeping distinct reachable
    /// `PrivateNs` indices unmerged).
    pub fn compact(&self, reach: &PoolReachability) -> Result<(ConstantPool, PoolRemap), AbcError> {
        let mut new_pool = ConstantPool::new();
        let mut remap = PoolRemap::new(self);

        for (i, val) in self.iter_ints().enumerate() {
            let old = (i + 1) as u32;
            if reach.ints[old as usize] {
                remap.ints[old as usize] = new_pool.intern_int(val)?;
            }
        }
        for (i, val) in self.iter_uints().enumerate() {
            let old = (i + 1) as u32;
            if reach.uints[old as usize] {
                remap.uints[old as usize] = new_pool.intern_uint(val)?;
            }
        }
        for (i, bits) in self.iter_double_bits().enumerate() {
            let old = (i + 1) as u32;
            if reach.doubles[old as usize] {
                remap.doubles[old as usize] = new_pool.intern_double_bits(bits)?;
            }
        }
        for (i, s) in self.iter_strings().enumerate() {
            let old = (i + 1) as u32;
            if reach.strings[old as usize] {
                remap.strings[old as usize] = new_pool.intern_string(s.clone())?;
            }
        }
        for (i, ns) in self.iter_namespaces().enumerate() {
            let old = (i + 1) as u32;
            if reach.namespaces[old as usize] {
                let mapped_name = remap.strings[ns.name as usize];
                let mapped_ns = NamespaceInfo {
                    kind: ns.kind,
                    name: mapped_name,
                };
                // PrivateNs uses alloc_private_namespace inside intern_namespace, so distinct
                // reachable PrivateNs entries are NEVER merged!
                remap.namespaces[old as usize] = new_pool.intern_namespace(mapped_ns)?;
            }
        }
        for (i, set) in self.iter_ns_sets().enumerate() {
            let old = (i + 1) as u32;
            if reach.ns_sets[old as usize] {
                let mapped: Vec<u32> = set
                    .as_slice()
                    .iter()
                    .map(|&ns_idx| remap.namespaces[ns_idx as usize])
                    .collect();
                remap.ns_sets[old as usize] = new_pool.intern_ns_set(NsSet::new(mapped))?;
            }
        }

        // Pass 1 for multinames: all non-TypeName entries
        let mut pending_typenames: Vec<(u32, u32, SmallVec<[u32; 1]>)> = Vec::new();
        for (i, mn) in self.iter_multinames().enumerate() {
            let old = (i + 1) as u32;
            if !reach.multinames[old as usize] {
                continue;
            }
            match mn {
                MultinameInfo::QName { ns, name } => {
                    remap.multinames[old as usize] =
                        new_pool.intern_multiname(MultinameInfo::QName {
                            ns: remap.namespaces[*ns as usize],
                            name: remap.strings[*name as usize],
                        })?;
                }
                MultinameInfo::QNameA { ns, name } => {
                    remap.multinames[old as usize] =
                        new_pool.intern_multiname(MultinameInfo::QNameA {
                            ns: remap.namespaces[*ns as usize],
                            name: remap.strings[*name as usize],
                        })?;
                }
                MultinameInfo::RTQName { name } => {
                    remap.multinames[old as usize] =
                        new_pool.intern_multiname(MultinameInfo::RTQName {
                            name: remap.strings[*name as usize],
                        })?;
                }
                MultinameInfo::RTQNameA { name } => {
                    remap.multinames[old as usize] =
                        new_pool.intern_multiname(MultinameInfo::RTQNameA {
                            name: remap.strings[*name as usize],
                        })?;
                }
                MultinameInfo::RTQNameL => {
                    remap.multinames[old as usize] =
                        new_pool.intern_multiname(MultinameInfo::RTQNameL)?;
                }
                MultinameInfo::RTQNameLA => {
                    remap.multinames[old as usize] =
                        new_pool.intern_multiname(MultinameInfo::RTQNameLA)?;
                }
                MultinameInfo::Multiname { name, ns_set } => {
                    remap.multinames[old as usize] =
                        new_pool.intern_multiname(MultinameInfo::Multiname {
                            name: remap.strings[*name as usize],
                            ns_set: remap.ns_sets[*ns_set as usize],
                        })?;
                }
                MultinameInfo::MultinameA { name, ns_set } => {
                    remap.multinames[old as usize] =
                        new_pool.intern_multiname(MultinameInfo::MultinameA {
                            name: remap.strings[*name as usize],
                            ns_set: remap.ns_sets[*ns_set as usize],
                        })?;
                }
                MultinameInfo::MultinameL { ns_set } => {
                    remap.multinames[old as usize] =
                        new_pool.intern_multiname(MultinameInfo::MultinameL {
                            ns_set: remap.ns_sets[*ns_set as usize],
                        })?;
                }
                MultinameInfo::MultinameLA { ns_set } => {
                    remap.multinames[old as usize] =
                        new_pool.intern_multiname(MultinameInfo::MultinameLA {
                            ns_set: remap.ns_sets[*ns_set as usize],
                        })?;
                }
                MultinameInfo::TypeName { qname, params } => {
                    let q_ready = remap.multinames[*qname as usize] != 0;
                    let p_ready = params
                        .iter()
                        .all(|&p| p == 0 || remap.multinames[p as usize] != 0);
                    if q_ready && p_ready {
                        let mapped_q = remap.multinames[*qname as usize];
                        let mapped_params: SmallVec<[u32; 1]> = params
                            .iter()
                            .map(|&p| if p == 0 { 0 } else { remap.multinames[p as usize] })
                            .collect();
                        remap.multinames[old as usize] =
                            new_pool.intern_multiname(MultinameInfo::TypeName {
                                qname: mapped_q,
                                params: mapped_params,
                            })?;
                    } else {
                        pending_typenames.push((old, *qname, params.clone()));
                    }
                }
            }
        }

        // Pass 2 for multinames: iteratively resolve nested/forward TypeNames
        loop {
            if pending_typenames.is_empty() {
                break;
            }
            let mut progressed = false;
            let mut next_pending = Vec::new();
            for (old, qname, params) in pending_typenames {
                let q_ready = remap.multinames[qname as usize] != 0;
                let p_ready = params
                    .iter()
                    .all(|&p| p == 0 || remap.multinames[p as usize] != 0);
                if q_ready && p_ready {
                    let mapped_q = remap.multinames[qname as usize];
                    let mapped_params: SmallVec<[u32; 1]> = params
                        .iter()
                        .map(|&p| if p == 0 { 0 } else { remap.multinames[p as usize] })
                        .collect();
                    remap.multinames[old as usize] =
                        new_pool.intern_multiname(MultinameInfo::TypeName {
                            qname: mapped_q,
                            params: mapped_params,
                        })?;
                    progressed = true;
                } else {
                    next_pending.push((old, qname, params));
                }
            }
            pending_typenames = next_pending;
            if !progressed {
                // Pathological cyclic TypeName fallback: assign consecutive slots first, then populate.
                let base = new_pool.multiname_len() as usize;
                for (offset, &(old, _, _)) in pending_typenames.iter().enumerate() {
                    let new_idx = Self::next_pool_idx(base + offset)?;
                    remap.multinames[old as usize] = new_idx;
                }
                for (old, qname, params) in pending_typenames {
                    let mapped_q = remap.multinames[qname as usize];
                    let mapped_params: SmallVec<[u32; 1]> = params
                        .iter()
                        .map(|&p| if p == 0 { 0 } else { remap.multinames[p as usize] })
                        .collect();
                    let mn = MultinameInfo::TypeName {
                        qname: mapped_q,
                        params: mapped_params,
                    };
                    let idx = remap.multinames[old as usize];
                    new_pool.overlay.multiname_lookup.entry(mn.clone()).or_insert(idx);
                    new_pool.overlay.multinames.push(mn);
                }
                break;
            }
        }

        // Freeze compacted entries into an immutable shared BasePool baseline
        new_pool.seal_into_base();

        Ok((new_pool, remap))
    }
}

// ============================================================================
// Mark-and-Sweep Pool Reachability & Index Remap Tables
// ============================================================================

/// Bitset-like reachability marks (indexed by 1-based pool index; index `0` is implicit).
#[derive(Debug, Clone)]
pub struct PoolReachability {
    pub ints: Vec<bool>,
    pub uints: Vec<bool>,
    pub doubles: Vec<bool>,
    pub strings: Vec<bool>,
    pub namespaces: Vec<bool>,
    pub ns_sets: Vec<bool>,
    pub multinames: Vec<bool>,
}

impl PoolReachability {
    pub fn new(pool: &ConstantPool) -> Self {
        Self {
            ints: vec![false; pool.int_len() as usize + 1],
            uints: vec![false; pool.uint_len() as usize + 1],
            doubles: vec![false; pool.double_len() as usize + 1],
            strings: vec![false; pool.string_len() as usize + 1],
            namespaces: vec![false; pool.namespace_len() as usize + 1],
            ns_sets: vec![false; pool.ns_set_len() as usize + 1],
            multinames: vec![false; pool.multiname_len() as usize + 1],
        }
    }

    #[inline]
    pub fn mark_int(&mut self, idx: u32) {
        if idx != 0 && (idx as usize) < self.ints.len() {
            self.ints[idx as usize] = true;
        }
    }

    #[inline]
    pub fn mark_uint(&mut self, idx: u32) {
        if idx != 0 && (idx as usize) < self.uints.len() {
            self.uints[idx as usize] = true;
        }
    }

    #[inline]
    pub fn mark_double(&mut self, idx: u32) {
        if idx != 0 && (idx as usize) < self.doubles.len() {
            self.doubles[idx as usize] = true;
        }
    }

    #[inline]
    pub fn mark_string(&mut self, idx: u32) {
        if idx != 0 && (idx as usize) < self.strings.len() {
            self.strings[idx as usize] = true;
        }
    }

    #[inline]
    pub fn mark_namespace(&mut self, idx: u32) {
        if idx != 0 && (idx as usize) < self.namespaces.len() {
            self.namespaces[idx as usize] = true;
        }
    }

    #[inline]
    pub fn mark_ns_set(&mut self, idx: u32) {
        if idx != 0 && (idx as usize) < self.ns_sets.len() {
            self.ns_sets[idx as usize] = true;
        }
    }

    #[inline]
    pub fn mark_multiname(&mut self, idx: u32) {
        if idx != 0 && (idx as usize) < self.multinames.len() {
            self.multinames[idx as usize] = true;
        }
    }

    /// Marks the pool entry referenced by `(val, kind)` for `OptionDetail` or `TraitSlot`/`TraitConst`.
    pub fn mark_constant(&mut self, val: u32, kind: ConstantKind) {
        match kind {
            ConstantKind::Int => self.mark_int(val),
            ConstantKind::Uint => self.mark_uint(val),
            ConstantKind::Double => self.mark_double(val),
            ConstantKind::Utf8 => self.mark_string(val),
            ConstantKind::Namespace
            | ConstantKind::PackageNamespace
            | ConstantKind::PackageInternalNs
            | ConstantKind::ProtectedNamespace
            | ConstantKind::ExplicitNamespace
            | ConstantKind::StaticProtectedNs
            | ConstantKind::PrivateNs => self.mark_namespace(val),
            ConstantKind::Undefined
            | ConstantKind::Float
            | ConstantKind::False
            | ConstantKind::True
            | ConstantKind::Null => {}
        }
    }

    /// Transitively marks all cross-pool dependencies (`TypeName` -> `Multiname` -> `NsSet` ->
    /// `Namespace` -> `String`).
    pub fn close_transitive(&mut self, pool: &ConstantPool) {
        // Transitive closure over recursive TypeName multinames
        let mut changed = true;
        while changed {
            changed = false;
            for (i, mn) in pool.iter_multinames().enumerate() {
                let idx = i + 1;
                if !self.multinames[idx] {
                    continue;
                }
                match mn {
                    MultinameInfo::QName { ns, name } | MultinameInfo::QNameA { ns, name } => {
                        self.mark_namespace(*ns);
                        self.mark_string(*name);
                    }
                    MultinameInfo::RTQName { name } | MultinameInfo::RTQNameA { name } => {
                        self.mark_string(*name);
                    }
                    MultinameInfo::RTQNameL | MultinameInfo::RTQNameLA => {}
                    MultinameInfo::Multiname { name, ns_set }
                    | MultinameInfo::MultinameA { name, ns_set } => {
                        self.mark_string(*name);
                        self.mark_ns_set(*ns_set);
                    }
                    MultinameInfo::MultinameL { ns_set }
                    | MultinameInfo::MultinameLA { ns_set } => {
                        self.mark_ns_set(*ns_set);
                    }
                    MultinameInfo::TypeName { qname, params } => {
                        if *qname != 0
                            && (*qname as usize) < self.multinames.len()
                            && !self.multinames[*qname as usize]
                        {
                            self.multinames[*qname as usize] = true;
                            changed = true;
                        }
                        for &p in params {
                            if p != 0
                                && (p as usize) < self.multinames.len()
                                && !self.multinames[p as usize]
                            {
                                self.multinames[p as usize] = true;
                                changed = true;
                            }
                        }
                    }
                }
            }
        }

        // NsSet -> Namespace
        for (i, set) in pool.iter_ns_sets().enumerate() {
            if self.ns_sets[i + 1] {
                for &ns_idx in set.as_slice() {
                    self.mark_namespace(ns_idx);
                }
            }
        }

        // Namespace -> String
        for (i, ns) in pool.iter_namespaces().enumerate() {
            if self.namespaces[i + 1] {
                self.mark_string(ns.name);
            }
        }
    }
}

/// Old-to-new 1-based index remapping tables returned by [`ConstantPool::compact`].
#[derive(Debug, Clone)]
pub struct PoolRemap {
    pub ints: Vec<u32>,
    pub uints: Vec<u32>,
    pub doubles: Vec<u32>,
    pub strings: Vec<u32>,
    pub namespaces: Vec<u32>,
    pub ns_sets: Vec<u32>,
    pub multinames: Vec<u32>,
}

impl PoolRemap {
    fn new(pool: &ConstantPool) -> Self {
        Self {
            ints: vec![0; pool.int_len() as usize + 1],
            uints: vec![0; pool.uint_len() as usize + 1],
            doubles: vec![0; pool.double_len() as usize + 1],
            strings: vec![0; pool.string_len() as usize + 1],
            namespaces: vec![0; pool.namespace_len() as usize + 1],
            ns_sets: vec![0; pool.ns_set_len() as usize + 1],
            multinames: vec![0; pool.multiname_len() as usize + 1],
        }
    }

    #[inline]
    pub fn remap_int(&self, idx: u32) -> u32 {
        self.ints.get(idx as usize).copied().unwrap_or(0)
    }

    #[inline]
    pub fn remap_uint(&self, idx: u32) -> u32 {
        self.uints.get(idx as usize).copied().unwrap_or(0)
    }

    #[inline]
    pub fn remap_double(&self, idx: u32) -> u32 {
        self.doubles.get(idx as usize).copied().unwrap_or(0)
    }

    #[inline]
    pub fn remap_string(&self, idx: u32) -> u32 {
        self.strings.get(idx as usize).copied().unwrap_or(0)
    }

    #[inline]
    pub fn remap_namespace(&self, idx: u32) -> u32 {
        self.namespaces.get(idx as usize).copied().unwrap_or(0)
    }

    #[inline]
    pub fn remap_ns_set(&self, idx: u32) -> u32 {
        self.ns_sets.get(idx as usize).copied().unwrap_or(0)
    }

    #[inline]
    pub fn remap_multiname(&self, idx: u32) -> u32 {
        self.multinames.get(idx as usize).copied().unwrap_or(0)
    }

    /// Remaps `(val, kind)` for `OptionDetail` or `TraitSlot`/`TraitConst`.
    pub fn remap_constant(&self, val: u32, kind: ConstantKind) -> u32 {
        match kind {
            ConstantKind::Int => self.remap_int(val),
            ConstantKind::Uint => self.remap_uint(val),
            ConstantKind::Double => self.remap_double(val),
            ConstantKind::Utf8 => self.remap_string(val),
            ConstantKind::Namespace
            | ConstantKind::PackageNamespace
            | ConstantKind::PackageInternalNs
            | ConstantKind::ProtectedNamespace
            | ConstantKind::ExplicitNamespace
            | ConstantKind::StaticProtectedNs
            | ConstantKind::PrivateNs => self.remap_namespace(val),
            ConstantKind::Undefined
            | ConstantKind::Float
            | ConstantKind::False
            | ConstantKind::True
            | ConstantKind::Null => val,
        }
    }
}
