//! SWF `TagSlot`, `HeaderEncoding`, `TagOrigin`, `TagPayload`, `TypedTag`, and tag code constants.

pub mod decode;
pub mod encode;
pub mod types;

pub use types::*;

use crate::buffer::{PayloadSlice, SwfString};
use afdec_core::{ByteSpan, CharacterId, ClusterId, Rgb, TagSlotId};
use smallvec::{smallvec, SmallVec};
use std::sync::Arc;

/// Canonical SWF tag code constants (Tier-1 modeled + Tier-2 known opaque tags).
pub mod tag_code {
    // Tier-1: Control & Metadata
    pub const END: u16 = 0;
    pub const SHOW_FRAME: u16 = 1;
    pub const SET_BACKGROUND_COLOR: u16 = 9;
    pub const PRODUCT_INFO: u16 = 41;
    pub const FRAME_LABEL: u16 = 43;
    pub const ENABLE_DEBUGGER: u16 = 58;
    pub const ENABLE_DEBUGGER2: u16 = 64;
    pub const SCRIPT_LIMITS: u16 = 65;
    pub const SET_TAB_INDEX: u16 = 66;
    pub const FILE_ATTRIBUTES: u16 = 69;
    pub const METADATA: u16 = 77;
    pub const DEFINE_SCENE_AND_FRAME_LABEL_DATA: u16 = 86;

    // Tier-1: DisplayList
    pub const PLACE_OBJECT: u16 = 4;
    pub const REMOVE_OBJECT: u16 = 5;
    pub const PLACE_OBJECT2: u16 = 26;
    pub const REMOVE_OBJECT2: u16 = 28;
    pub const PLACE_OBJECT3: u16 = 70;
    pub const PLACE_OBJECT4: u16 = 94;

    // Tier-1: Vector & Morphing
    pub const DEFINE_SHAPE: u16 = 2;
    pub const DEFINE_SHAPE2: u16 = 22;
    pub const DEFINE_SHAPE3: u16 = 32;
    pub const DEFINE_MORPH_SHAPE: u16 = 46;
    pub const DEFINE_SCALING_GRID: u16 = 78;
    pub const DEFINE_SHAPE4: u16 = 83;
    pub const DEFINE_MORPH_SHAPE2: u16 = 84;

    // Tier-1: Text & Font
    pub const DEFINE_FONT: u16 = 10;
    pub const DEFINE_TEXT: u16 = 11;
    pub const DEFINE_FONT_INFO: u16 = 13;
    pub const DEFINE_TEXT2: u16 = 33;
    pub const DEFINE_EDIT_TEXT: u16 = 37;
    pub const DEFINE_FONT2: u16 = 48;
    pub const DEFINE_FONT_INFO2: u16 = 62;
    pub const DEFINE_FONT_ALIGN_ZONES: u16 = 73;
    pub const CSM_TEXT_SETTINGS: u16 = 74;
    pub const DEFINE_FONT3: u16 = 75;
    pub const DEFINE_FONT_NAME: u16 = 88;

    // Tier-1: Interactive & Components
    pub const DEFINE_BUTTON: u16 = 7;
    pub const DEFINE_BUTTON_SOUND: u16 = 17;
    pub const DEFINE_BUTTON_CXFORM: u16 = 23;
    pub const DEFINE_BUTTON2: u16 = 34;
    pub const DEFINE_SPRITE: u16 = 39;

    // Tier-1: Asset Linking & Bitmaps
    pub const DEFINE_BITS: u16 = 6;
    pub const JPEG_TABLES: u16 = 8;
    pub const DEFINE_BITS_LOSSLESS: u16 = 20;
    pub const DEFINE_BITS_JPEG2: u16 = 21;
    pub const DEFINE_BITS_JPEG3: u16 = 35;
    pub const DEFINE_BITS_LOSSLESS2: u16 = 36;
    pub const EXPORT_ASSETS: u16 = 56;
    pub const IMPORT_ASSETS: u16 = 57;
    pub const IMPORT_ASSETS2: u16 = 71;
    pub const SYMBOL_CLASS: u16 = 76;
    pub const DEFINE_BINARY_DATA: u16 = 87;
    pub const DEFINE_BITS_JPEG4: u16 = 90;

    // Tier-1: Dual-VM Scripts
    pub const DO_ACTION: u16 = 12;
    pub const DO_INIT_ACTION: u16 = 59;
    pub const DO_ABC: u16 = 72;
    pub const DO_ABC2: u16 = 82;

    // Tier-2: Known Opaque Tags
    pub const FREE_CHARACTER: u16 = 3;
    pub const DEFINE_SOUND: u16 = 14;
    pub const START_SOUND: u16 = 15;
    pub const SOUND_STREAM_HEAD: u16 = 18;
    pub const SOUND_STREAM_BLOCK: u16 = 19;
    pub const PROTECT: u16 = 24;
    pub const DEFINE_VIDEO: u16 = 38;
    pub const NAME_CHARACTER: u16 = 40;
    pub const DEFINE_TEXT_FORMAT: u16 = 42;
    pub const SOUND_STREAM_HEAD2: u16 = 45;
    pub const DEFINE_VIDEO_STREAM: u16 = 60;
    pub const VIDEO_FRAME: u16 = 61;
    pub const START_SOUND2: u16 = 89;
    pub const DEFINE_FONT4: u16 = 91;
}

/// Preserves the exact SWF `RecordHeader` wire form (`2`-byte short vs `6`-byte long).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HeaderEncoding {
    /// 2-byte short header (valid only when `body.len() < 63`).
    Short,
    /// 6-byte long header (`body.len() >= 63`, or explicitly forced long in the original SWF).
    ForcedLong,
}

/// Original spans of a parsed tag inside the top-level `RawSwfBuffer`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TagOrigin {
    pub header_span: ByteSpan,
    pub body_span: ByteSpan,
}

/// Span-preserving tag slot in either the root movie timeline or a nested `DefineSprite`.
#[derive(Debug, Clone)]
pub struct TagSlot {
    /// Stable logical slot identifier within its owning timeline.
    pub slot_id: TagSlotId,
    /// SWF tag type code (`0..=1023`).
    pub code: u16,
    /// Original byte spans inside `RawSwfBuffer`, if parsed from an input SWF.
    pub origin: Option<TagOrigin>,
    /// Wire header encoding form; preserved on clean and `< 63B` dirty re-emission.
    pub header_encoding: HeaderEncoding,
    /// Parsed Tier-1 typed payload or lossless Tier-2 opaque payload.
    pub payload: TagPayload,
    /// Dirty flag: only `dirty == true` (or `origin.is_none()`, or dirty `DefineSprite` children)
    /// triggers re-serialization.
    pub dirty: bool,
    /// Optional AVM1 `TimelineCodeCluster` membership (protects indivisible cross-tag byte spans).
    pub cluster_id: Option<ClusterId>,
}

/// Returns `true` for SWF tags whose streaming reader in Flash Player 32 requires a 6-byte
/// long `RecordHeader` (`0x3F` + `u32` length) even when `body_len < 63`.
#[inline]
pub const fn tag_requires_long_header(code: u16) -> bool {
    matches!(
        code,
        tag_code::DEFINE_BITS
            | tag_code::JPEG_TABLES
            | tag_code::SOUND_STREAM_BLOCK
            | tag_code::DEFINE_BITS_LOSSLESS
            | tag_code::DEFINE_BITS_JPEG2
            | tag_code::DEFINE_BITS_JPEG3
            | tag_code::DEFINE_BITS_LOSSLESS2
            | tag_code::DEFINE_BINARY_DATA
            | tag_code::DEFINE_BITS_JPEG4
    )
}

impl TagSlot {
    /// Creates a new authored (dirty) Tier-1 `TagSlot` with automatic `HeaderEncoding`
    /// (`ForcedLong` for tags where Flash Player 32 mandates 6-byte long headers; otherwise
    /// `Short`, automatically upgraded to 6-byte long header during emission if length >= 63).
    pub fn new_parsed(slot_id: TagSlotId, tag: TypedTag) -> Self {
        let code = tag.tag_code();
        Self {
            slot_id,
            code,
            origin: None,
            header_encoding: if tag_requires_long_header(code) {
                HeaderEncoding::ForcedLong
            } else {
                HeaderEncoding::Short
            },
            payload: TagPayload::Parsed(Arc::new(tag)),
            dirty: true,
            cluster_id: None,
        }
    }

    /// Creates a new authored (dirty) Tier-2 opaque `TagSlot`.
    pub fn new_opaque(
        slot_id: TagSlotId,
        code: u16,
        bytes: impl Into<Arc<[u8]>>,
        header_encoding: HeaderEncoding,
    ) -> Self {
        let owned: Arc<[u8]> = bytes.into();
        let (defined_id, referenced_ids) = decode::extract_opaque_dependencies(code, &owned);
        let header_encoding = if tag_requires_long_header(code) {
            HeaderEncoding::ForcedLong
        } else {
            header_encoding
        };
        Self {
            slot_id,
            code,
            origin: None,
            header_encoding,
            payload: TagPayload::Opaque {
                span: ByteSpan::EMPTY,
                owned: Some(owned),
                defined_id,
                referenced_ids,
            },
            dirty: true,
            cluster_id: None,
        }
    }

    /// Replaces this slot's payload with a strongly-typed Tier-1 `TypedTag`, syncing `code`
    /// and marking `dirty = true`.
    pub fn set_parsed(&mut self, tag: TypedTag) {
        self.code = tag.tag_code();
        if tag_requires_long_header(self.code) {
            self.header_encoding = HeaderEncoding::ForcedLong;
        }
        self.payload = TagPayload::Parsed(Arc::new(tag));
        self.dirty = true;
    }

    /// Replaces this slot's payload with Tier-2 opaque bytes, automatically re-extracting
    /// `defined_id` / `referenced_ids`, syncing `code`, and marking `dirty = true`.
    pub fn set_opaque_bytes(&mut self, code: u16, bytes: impl Into<Arc<[u8]>>) {
        let owned: Arc<[u8]> = bytes.into();
        let (defined_id, referenced_ids) = decode::extract_opaque_dependencies(code, &owned);
        self.code = code;
        if tag_requires_long_header(code) {
            self.header_encoding = HeaderEncoding::ForcedLong;
        }
        self.payload = TagPayload::Opaque {
            span: ByteSpan::EMPTY,
            owned: Some(owned),
            defined_id,
            referenced_ids,
        };
        self.dirty = true;
    }

    /// Returns `true` if this slot or any nested `DefineSprite` sub-slot requires re-encoding.
    ///
    /// Detects explicit `dirty` flags, authored slots (`origin.is_none()`), tag-code/payload drift,
    /// owned opaque byte overrides, and any structural or child mutation inside `DefineSprite`
    /// (including sub-tag edits, insertions, deletions, reorderings, or trailing-byte overrides)
    /// even when outer `dirty` and `sub_tags_dirty` were left `false`.
    pub fn needs_reencode(&self) -> bool {
        self.needs_reencode_inner(None)
    }

    /// Same as [`Self::needs_reencode`], additionally cross-checking `DefineSprite` header fields
    /// (`id` and `frame_count`) against `raw` so direct field edits are never skipped by Fast Path.
    pub fn needs_reencode_in(&self, raw: &[u8]) -> bool {
        self.needs_reencode_inner(Some(raw))
    }

    fn needs_reencode_inner(&self, raw: Option<&[u8]>) -> bool {
        if self.dirty {
            return true;
        }
        let Some(orig) = self.origin else {
            return true;
        };
        match &self.payload {
            TagPayload::Opaque { owned, span, .. } => owned.is_some() || *span != orig.body_span,
            TagPayload::Parsed(typed) => {
                if typed.tag_code() != self.code {
                    return true;
                }
                if let TypedTag::DefineSprite(ref sprite) = **typed {
                    if sprite.sub_tags_dirty || orig.body_span.len() < 4 {
                        return true;
                    }
                    if let Some(raw_bytes) = raw {
                        let b = orig.body_span.start as usize;
                        let expected_hdr = [
                            (sprite.id.0 & 0xFF) as u8,
                            (sprite.id.0 >> 8) as u8,
                            (sprite.frame_count & 0xFF) as u8,
                            (sprite.frame_count >> 8) as u8,
                        ];
                        if raw_bytes.get(b..b + 4) != Some(&expected_hdr) {
                            return true;
                        }
                    }
                    let mut cursor = orig.body_span.start + 4;
                    for sub in &sprite.sub_tags {
                        if sub.needs_reencode_inner(raw) {
                            return true;
                        }
                        let Some(sub_orig) = sub.origin else {
                            return true;
                        };
                        if sub_orig.header_span.start != cursor
                            || sub_orig.header_span.end != sub_orig.body_span.start
                        {
                            return true;
                        }
                        cursor = sub_orig.body_span.end;
                    }
                    match &sprite.trailing_bytes {
                        None => cursor != orig.body_span.end,
                        Some(PayloadSlice::Span(ts)) => {
                            ts.start != cursor || ts.end != orig.body_span.end
                        }
                        Some(PayloadSlice::Owned(_)) => true,
                    }
                } else {
                    false
                }
            }
        }
    }

    /// Returns all `CharacterId`s defined by this tag (`0` for non-defining tags, `1` for `Define*`,
    /// `N` for `ImportAssets` / `ImportAssets2`).
    pub fn defined_ids(&self) -> SmallVec<[CharacterId; 1]> {
        match &self.payload {
            TagPayload::Parsed(typed) => typed.defined_ids(),
            TagPayload::Opaque { defined_id, .. } => match *defined_id {
                Some(id) => smallvec![id],
                None => SmallVec::new(),
            },
        }
    }

    /// Returns the single primary `CharacterId` defined by this tag, if any.
    pub fn defined_id(&self) -> Option<CharacterId> {
        self.defined_ids().into_iter().next()
    }

    /// Returns all strong (non-shape-fill) `CharacterId`s referenced by this tag.
    /// Excludes `SymbolClass(0)` (Document Class).
    pub fn referenced_ids(&self) -> Vec<CharacterId> {
        match &self.payload {
            TagPayload::Parsed(typed) => typed.referenced_ids(),
            TagPayload::Opaque { referenced_ids, .. } => referenced_ids.clone(),
        }
    }

    /// Returns initial bitmap fill `CharacterId`s referenced inside `DefineShape` / `DefineMorphShape`.
    pub fn shape_bitmap_refs(&self) -> &[CharacterId] {
        match &self.payload {
            TagPayload::Parsed(typed) => match &**typed {
                TypedTag::DefineShape(s) => &s.initial_bitmap_refs,
                TypedTag::DefineMorphShape(m) => &m.initial_bitmap_refs,
                _ => &[],
            },
            TagPayload::Opaque { .. } => &[],
        }
    }
}

/// Payload carried by a [`TagSlot`].
#[derive(Debug, Clone)]
pub enum TagPayload {
    /// Strongly-typed Tier-1 tag supporting semantic projection and partial CoW mutation.
    Parsed(Arc<TypedTag>),
    /// Tier-2 or unknown/private obfuscation tag (such as `Tag 253`), preserved losslessly.
    Opaque {
        span: ByteSpan,
        owned: Option<Arc<[u8]>>,
        defined_id: Option<CharacterId>,
        referenced_ids: Vec<CharacterId>,
    },
}

/// Complete Tier-1 strongly-typed SWF tag enum covering every Tier-1 tag in `docs/spec/01` §4.
#[derive(Debug, Clone)]
pub enum TypedTag {
    // Control & Metadata
    End,
    ShowFrame,
    SetBackgroundColor(Rgb),
    FrameLabel(FrameLabelTag),
    FileAttributes(FileAttributesTag),
    Metadata(SwfString),
    SetTabIndex(SetTabIndexTag),
    EnableDebugger(SwfString),
    EnableDebugger2(EnableDebugger2Tag),
    ScriptLimits(ScriptLimitsTag),
    ProductInfo(ProductInfoTag),
    DefineSceneAndFrameLabelData(DefineSceneAndFrameLabelDataTag),

    // DisplayList
    PlaceObject(PlaceObjectTag),
    RemoveObject(RemoveObjectTag),
    PlaceObject2(PlaceObject2Tag),
    RemoveObject2(RemoveObject2Tag),
    PlaceObject3(PlaceObject3Tag),
    PlaceObject4(PlaceObject4Tag),

    // Vector & Morphing
    DefineShape(DefineShapeTag),
    DefineMorphShape(DefineMorphShapeTag),
    DefineScalingGrid(DefineScalingGridTag),

    // Text & Font
    DefineText(DefineTextTag),
    DefineEditText(DefineEditTextTag),
    DefineFont(DefineFontTag),
    DefineFontInfo(DefineFontInfoTag),
    DefineFont2(DefineFont2Tag),
    DefineFontAlignZones(DefineFontAlignZonesTag),
    CsmTextSettings(CsmTextSettingsTag),
    DefineFontName(DefineFontNameTag),

    // Interactive & Components
    DefineSprite(DefineSpriteTag),
    DefineButton(DefineButtonTag),
    DefineButton2(DefineButton2Tag),
    DefineButtonCxform(DefineButtonCxformTag),
    DefineButtonSound(DefineButtonSoundTag),

    // Asset Linking & Bitmaps
    ExportAssets(ExportAssetsTag),
    ImportAssets(ImportAssetsTag),
    SymbolClass(SymbolClassTag),
    DefineBinaryData(DefineBinaryDataTag),
    JpegTables(PayloadSlice),
    DefineBits(DefineBitsTag),
    DefineBitsJpeg2(DefineBitsJpeg2Tag),
    DefineBitsJpeg3(DefineBitsJpeg3Tag),
    DefineBitsJpeg4(DefineBitsJpeg4Tag),
    DefineBitsLossless(DefineBitsLosslessTag),

    // Dual-VM Scripts
    DoAction(PayloadSlice),
    DoInitAction(DoInitActionTag),
    DoAbc(PayloadSlice),
    DoAbc2(DoAbc2Tag),
}

impl TypedTag {
    /// Returns the SWF tag code corresponding to this variant.
    pub const fn tag_code(&self) -> u16 {
        use tag_code::*;
        match self {
            Self::End => END,
            Self::ShowFrame => SHOW_FRAME,
            Self::SetBackgroundColor(_) => SET_BACKGROUND_COLOR,
            Self::FrameLabel(_) => FRAME_LABEL,
            Self::FileAttributes(_) => FILE_ATTRIBUTES,
            Self::Metadata(_) => METADATA,
            Self::SetTabIndex(_) => SET_TAB_INDEX,
            Self::EnableDebugger(_) => ENABLE_DEBUGGER,
            Self::EnableDebugger2(_) => ENABLE_DEBUGGER2,
            Self::ScriptLimits(_) => SCRIPT_LIMITS,
            Self::ProductInfo(_) => PRODUCT_INFO,
            Self::DefineSceneAndFrameLabelData(_) => DEFINE_SCENE_AND_FRAME_LABEL_DATA,
            Self::PlaceObject(_) => PLACE_OBJECT,
            Self::RemoveObject(_) => REMOVE_OBJECT,
            Self::PlaceObject2(_) => PLACE_OBJECT2,
            Self::RemoveObject2(_) => REMOVE_OBJECT2,
            Self::PlaceObject3(_) => PLACE_OBJECT3,
            Self::PlaceObject4(_) => PLACE_OBJECT4,
            Self::DefineShape(s) => s.version.tag_code(),
            Self::DefineMorphShape(m) => {
                if m.is_v2 {
                    DEFINE_MORPH_SHAPE2
                } else {
                    DEFINE_MORPH_SHAPE
                }
            }
            Self::DefineScalingGrid(_) => DEFINE_SCALING_GRID,
            Self::DefineText(t) => {
                if t.has_alpha {
                    DEFINE_TEXT2
                } else {
                    DEFINE_TEXT
                }
            }
            Self::DefineEditText(_) => DEFINE_EDIT_TEXT,
            Self::DefineFont(_) => DEFINE_FONT,
            Self::DefineFontInfo(f) => {
                if f.is_v2 {
                    DEFINE_FONT_INFO2
                } else {
                    DEFINE_FONT_INFO
                }
            }
            Self::DefineFont2(f) => {
                if f.is_v3 {
                    DEFINE_FONT3
                } else {
                    DEFINE_FONT2
                }
            }
            Self::DefineFontAlignZones(_) => DEFINE_FONT_ALIGN_ZONES,
            Self::CsmTextSettings(_) => CSM_TEXT_SETTINGS,
            Self::DefineFontName(_) => DEFINE_FONT_NAME,
            Self::DefineSprite(_) => DEFINE_SPRITE,
            Self::DefineButton(_) => DEFINE_BUTTON,
            Self::DefineButton2(_) => DEFINE_BUTTON2,
            Self::DefineButtonCxform(_) => DEFINE_BUTTON_CXFORM,
            Self::DefineButtonSound(_) => DEFINE_BUTTON_SOUND,
            Self::ExportAssets(_) => EXPORT_ASSETS,
            Self::ImportAssets(i) => {
                if i.is_v2 {
                    IMPORT_ASSETS2
                } else {
                    IMPORT_ASSETS
                }
            }
            Self::SymbolClass(_) => SYMBOL_CLASS,
            Self::DefineBinaryData(_) => DEFINE_BINARY_DATA,
            Self::JpegTables(_) => JPEG_TABLES,
            Self::DefineBits(_) => DEFINE_BITS,
            Self::DefineBitsJpeg2(_) => DEFINE_BITS_JPEG2,
            Self::DefineBitsJpeg3(_) => DEFINE_BITS_JPEG3,
            Self::DefineBitsJpeg4(_) => DEFINE_BITS_JPEG4,
            Self::DefineBitsLossless(b) => {
                if b.has_alpha {
                    DEFINE_BITS_LOSSLESS2
                } else {
                    DEFINE_BITS_LOSSLESS
                }
            }
            Self::DoAction(_) => DO_ACTION,
            Self::DoInitAction(_) => DO_INIT_ACTION,
            Self::DoAbc(_) => DO_ABC,
            Self::DoAbc2(_) => DO_ABC2,
        }
    }

    /// Returns all `CharacterId`s defined by this tag.
    pub fn defined_ids(&self) -> SmallVec<[CharacterId; 1]> {
        match self {
            Self::DefineShape(s) => smallvec![s.id],
            Self::DefineMorphShape(m) => smallvec![m.id],
            Self::DefineText(t) => smallvec![t.id],
            Self::DefineEditText(t) => smallvec![t.id],
            Self::DefineFont(f) => smallvec![f.id],
            Self::DefineFont2(f) => smallvec![f.id],
            Self::DefineSprite(s) => smallvec![s.id],
            Self::DefineButton(b) => smallvec![b.id],
            Self::DefineButton2(b) => smallvec![b.id],
            Self::DefineBinaryData(b) => smallvec![b.id],
            Self::DefineBits(b) => smallvec![b.id],
            Self::DefineBitsJpeg2(b) => smallvec![b.id],
            Self::DefineBitsJpeg3(b) => smallvec![b.id],
            Self::DefineBitsJpeg4(b) => smallvec![b.id],
            Self::DefineBitsLossless(b) => smallvec![b.id],
            Self::ImportAssets(imp) => imp.imports.iter().map(|e| e.id).collect(),
            _ => SmallVec::new(),
        }
    }

    /// Returns all strong `CharacterId`s referenced by this tag (excluding `SymbolClass(0)`).
    pub fn referenced_ids(&self) -> Vec<CharacterId> {
        match self {
            Self::PlaceObject(p) => vec![p.character_id],
            Self::RemoveObject(r) => vec![r.character_id],
            Self::PlaceObject2(p) => p.character_id.into_iter().collect(),
            Self::PlaceObject3(p) => p.character_id.into_iter().collect(),
            Self::PlaceObject4(p) => p.base.character_id.into_iter().collect(),
            Self::DefineScalingGrid(g) => vec![g.character_id],
            Self::DefineText(t) => t.records.iter().filter_map(|r| r.font_id).collect(),
            Self::DefineEditText(t) => t.font_id.into_iter().collect(),
            Self::DefineFontInfo(f) => vec![f.font_id],
            Self::DefineFontAlignZones(f) => vec![f.font_id],
            Self::CsmTextSettings(c) => vec![c.text_id],
            Self::DefineFontName(f) => vec![f.font_id],
            Self::DefineSprite(s) => {
                let mut refs = Vec::new();
                for sub in &s.sub_tags {
                    refs.extend(sub.referenced_ids());
                }
                refs
            }
            Self::DefineButton(b) => b.characters.iter().map(|c| c.character_id).collect(),
            Self::DefineButton2(b) => b.characters.iter().map(|c| c.character_id).collect(),
            Self::DefineButtonCxform(b) => vec![b.button_id],
            Self::DefineButtonSound(b) => {
                let mut refs = vec![b.button_id];
                for entry in [
                    &b.over_up_to_idle,
                    &b.idle_to_over_up,
                    &b.over_up_to_over_down,
                    &b.over_down_to_over_up,
                ]
                .into_iter()
                .flatten()
                {
                    refs.push(entry.0);
                }
                refs
            }
            Self::ExportAssets(e) => e.exports.iter().map(|x| x.id).collect(),
            Self::SymbolClass(s) => s
                .symbols
                .iter()
                .filter_map(|x| (!x.id.is_stage()).then_some(x.id))
                .collect(),
            Self::DoInitAction(a) => vec![a.sprite_id],
            _ => Vec::new(),
        }
    }
}
