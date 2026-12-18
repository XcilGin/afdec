//! Strongly-typed Tier-1 SWF tag payload structs and Tier-2 opaque metadata inspectors.

use crate::buffer::{PayloadSlice, SwfString};
use crate::tag::tag_code;
use crate::tag::TagSlot;
use afdec_core::{CharacterId, ColorTransform, Fixed16, Fixed8, Matrix2D, Rect, Rgba};

// ============================================================================
// Control & Metadata Tags
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameLabelTag {
    pub name: SwfString,
    /// SWF 6+ named anchor flag (present as trailing `0x01` byte).
    pub is_anchor: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FileAttributesTag {
    pub reserved_bit7: bool,
    pub use_direct_blit: bool,
    pub use_gpu: bool,
    pub has_metadata: bool,
    pub action_script_3: bool,
    pub no_cross_domain_cache: bool,
    pub swf_relative_urls: bool,
    pub use_network: bool,
    pub trailing_reserved: [u8; 3],
}

impl FileAttributesTag {
    pub fn from_bytes(bytes: [u8; 4]) -> Self {
        let f = bytes[0];
        Self {
            reserved_bit7: (f & 0x80) != 0,
            use_direct_blit: (f & 0x40) != 0,
            use_gpu: (f & 0x20) != 0,
            has_metadata: (f & 0x10) != 0,
            action_script_3: (f & 0x08) != 0,
            no_cross_domain_cache: (f & 0x04) != 0,
            swf_relative_urls: (f & 0x02) != 0,
            use_network: (f & 0x01) != 0,
            trailing_reserved: [bytes[1], bytes[2], bytes[3]],
        }
    }

    pub fn to_bytes(self) -> [u8; 4] {
        let mut f = 0u8;
        if self.reserved_bit7 {
            f |= 0x80;
        }
        if self.use_direct_blit {
            f |= 0x40;
        }
        if self.use_gpu {
            f |= 0x20;
        }
        if self.has_metadata {
            f |= 0x10;
        }
        if self.action_script_3 {
            f |= 0x08;
        }
        if self.no_cross_domain_cache {
            f |= 0x04;
        }
        if self.swf_relative_urls {
            f |= 0x02;
        }
        if self.use_network {
            f |= 0x01;
        }
        [
            f,
            self.trailing_reserved[0],
            self.trailing_reserved[1],
            self.trailing_reserved[2],
        ]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SetTabIndexTag {
    pub depth: u16,
    pub tab_index: u16,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnableDebugger2Tag {
    pub reserved: u16,
    pub password_md5: SwfString,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScriptLimitsTag {
    pub max_recursion_depth: u16,
    pub script_timeout_seconds: u16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProductInfoTag {
    pub product_id: u32,
    pub edition: u32,
    pub major_version: u8,
    pub minor_version: u8,
    pub build_number: u64,
    pub compile_date: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SceneRecord {
    /// 0-based root frame offset where this scene begins.
    pub frame_offset: u32,
    pub name: SwfString,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SceneFrameLabelRecord {
    /// 0-based root frame number.
    pub frame_num: u32,
    pub label: SwfString,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DefineSceneAndFrameLabelDataTag {
    pub scenes: Vec<SceneRecord>,
    pub frame_labels: Vec<SceneFrameLabelRecord>,
}

// ============================================================================
// DisplayList Tags, ClipActions, BlendModes & Filters
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlaceObjectTag {
    pub character_id: CharacterId,
    pub depth: u16,
    pub matrix: Matrix2D,
    pub color_transform: Option<ColorTransform>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RemoveObjectTag {
    pub character_id: CharacterId,
    pub depth: u16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RemoveObject2Tag {
    pub depth: u16,
}

/// AVM1 `CLIPACTIONS` attached to a `PlaceObject2` or `PlaceObject3` tag.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClipActions {
    pub reserved: u16,
    /// Bitwise OR of all record event flags (`u16` in SWF 5, `u32` in SWF 6+).
    pub all_event_flags: u32,
    pub records: Vec<ClipActionRecord>,
}

/// Bit mask for `ClipEventKeyPress` (SWF 6+, byte 2 bit 1 = `0x0002_0000`).
pub const CLIP_EVENT_KEY_PRESS: u32 = 0x0002_0000;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClipActionRecord {
    pub event_flags: u32,
    /// Present iff `(event_flags & CLIP_EVENT_KEY_PRESS) != 0` (SWF 6+).
    pub key_code: Option<u8>,
    /// Zero-copy AVM1 action bytecode slice (`ByteSpan` or owned `Arc<[u8]>`).
    pub action_bytes: PayloadSlice,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlaceObject2Tag {
    pub is_move: bool,
    pub depth: u16,
    pub character_id: Option<CharacterId>,
    pub matrix: Option<Matrix2D>,
    pub color_transform: Option<ColorTransform>,
    pub ratio: Option<u16>,
    pub name: Option<SwfString>,
    pub clip_depth: Option<u16>,
    pub clip_actions: Option<ClipActions>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlaceObject3Tag {
    pub is_move: bool,
    pub depth: u16,
    /// `PlaceFlagHasImage` (`flags2 & 0x10`).
    pub has_image: bool,
    /// Exact original `PlaceFlagHasClassName` (`flags2 & 0x08`) bit.
    pub has_class_name_flag: bool,
    /// Top reserved bit (`flags2 & 0x80`), preserved losslessly.
    pub reserved_flags2_hi: u8,
    pub class_name: Option<SwfString>,
    pub character_id: Option<CharacterId>,
    pub matrix: Option<Matrix2D>,
    pub color_transform: Option<ColorTransform>,
    pub ratio: Option<u16>,
    pub name: Option<SwfString>,
    pub clip_depth: Option<u16>,
    pub surface_filter_list: Option<Vec<SwfFilter>>,
    pub blend_mode: Option<BlendMode>,
    pub bitmap_cache: Option<u8>,
    pub visible: Option<u8>,
    pub background_color: Option<Rgba>,
    pub clip_actions: Option<ClipActions>,
}

/// SWF 19+ `PlaceObject4(94)` extending `PlaceObject3` with an optional trailing AMF3 metadata payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlaceObject4Tag {
    pub base: PlaceObject3Tag,
    pub amf_data: Option<PayloadSlice>,
}

/// SWF `PlaceObject3` / `DefineButton2` blend modes (preserving any unknown raw byte).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BlendMode {
    Normal,
    Layer,
    Multiply,
    Screen,
    Lighten,
    Darken,
    Difference,
    Add,
    Subtract,
    Invert,
    Alpha,
    Erase,
    Overlay,
    Hardlight,
    Raw(u8),
}

impl BlendMode {
    #[inline]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            0 | 1 => Self::Normal,
            2 => Self::Layer,
            3 => Self::Multiply,
            4 => Self::Screen,
            5 => Self::Lighten,
            6 => Self::Darken,
            7 => Self::Difference,
            8 => Self::Add,
            9 => Self::Subtract,
            10 => Self::Invert,
            11 => Self::Alpha,
            12 => Self::Erase,
            13 => Self::Overlay,
            14 => Self::Hardlight,
            other => Self::Raw(other),
        }
    }

    /// Note: preserves raw `0` vs `1` via `Raw(0)` if decoded with `from_u8_lossless`.
    #[inline]
    pub const fn from_u8_lossless(v: u8) -> Self {
        match v {
            1 => Self::Normal,
            2 => Self::Layer,
            3 => Self::Multiply,
            4 => Self::Screen,
            5 => Self::Lighten,
            6 => Self::Darken,
            7 => Self::Difference,
            8 => Self::Add,
            9 => Self::Subtract,
            10 => Self::Invert,
            11 => Self::Alpha,
            12 => Self::Erase,
            13 => Self::Overlay,
            14 => Self::Hardlight,
            other => Self::Raw(other),
        }
    }

    #[inline]
    pub const fn to_u8(self) -> u8 {
        match self {
            Self::Normal => 1,
            Self::Layer => 2,
            Self::Multiply => 3,
            Self::Screen => 4,
            Self::Lighten => 5,
            Self::Darken => 6,
            Self::Difference => 7,
            Self::Add => 8,
            Self::Subtract => 9,
            Self::Invert => 10,
            Self::Alpha => 11,
            Self::Erase => 12,
            Self::Overlay => 13,
            Self::Hardlight => 14,
            Self::Raw(v) => v,
        }
    }
}

/// All 8 SWF surface filter types (`FILTER` in `PlaceObject3` and `DefineButton2`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum SwfFilter {
    DropShadow {
        color: Rgba,
        blur_x: Fixed16,
        blur_y: Fixed16,
        angle: Fixed16,
        distance: Fixed16,
        strength: Fixed8,
        flags: u8,
    },
    Blur {
        blur_x: Fixed16,
        blur_y: Fixed16,
        flags: u8,
    },
    Glow {
        color: Rgba,
        blur_x: Fixed16,
        blur_y: Fixed16,
        strength: Fixed8,
        flags: u8,
    },
    Bevel {
        shadow_color: Rgba,
        highlight_color: Rgba,
        blur_x: Fixed16,
        blur_y: Fixed16,
        angle: Fixed16,
        distance: Fixed16,
        strength: Fixed8,
        flags: u8,
    },
    GradientGlow {
        colors: Vec<Rgba>,
        ratios: Vec<u8>,
        blur_x: Fixed16,
        blur_y: Fixed16,
        angle: Fixed16,
        distance: Fixed16,
        strength: Fixed8,
        flags: u8,
    },
    Convolution {
        matrix_x: u8,
        matrix_y: u8,
        divisor_bits: u32,
        bias_bits: u32,
        matrix_bits: Vec<u32>,
        default_color: Rgba,
        flags: u8,
    },
    ColorMatrix {
        matrix_bits: [u32; 20],
    },
    GradientBevel {
        colors: Vec<Rgba>,
        ratios: Vec<u8>,
        blur_x: Fixed16,
        blur_y: Fixed16,
        angle: Fixed16,
        distance: Fixed16,
        strength: Fixed8,
        flags: u8,
    },
}

// ============================================================================
// Vector & Morphing Tags
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShapeVersion {
    V1,
    V2,
    V3,
    V4,
}

impl ShapeVersion {
    #[inline]
    pub const fn tag_code(self) -> u16 {
        match self {
            Self::V1 => tag_code::DEFINE_SHAPE,
            Self::V2 => tag_code::DEFINE_SHAPE2,
            Self::V3 => tag_code::DEFINE_SHAPE3,
            Self::V4 => tag_code::DEFINE_SHAPE4,
        }
    }

    #[inline]
    pub const fn version_num(self) -> u8 {
        match self {
            Self::V1 => 1,
            Self::V2 => 2,
            Self::V3 => 3,
            Self::V4 => 4,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DefineShapeTag {
    pub version: ShapeVersion,
    pub id: CharacterId,
    pub shape_bounds: Rect,
    /// Present only for `DefineShape4`.
    pub edge_bounds: Option<Rect>,
    /// Present only for `DefineShape4` (bit 2: fill winding, bit 1: non-scaling strokes, bit 0: scaling strokes).
    pub shape4_flags: Option<u8>,
    /// Zero-copy `SHAPEWITHSTYLE` payload slice for Layer 3 (`afdec-vg`).
    pub shape_with_style: PayloadSlice,
    /// Bitmap `CharacterId`s extracted from the initial `FILLSTYLEARRAY` (excluding `0` and `0xFFFF`).
    pub initial_bitmap_refs: Vec<CharacterId>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DefineMorphShapeTag {
    pub is_v2: bool,
    pub id: CharacterId,
    pub start_bounds: Rect,
    pub end_bounds: Rect,
    pub start_edge_bounds: Option<Rect>,
    pub end_edge_bounds: Option<Rect>,
    pub morph2_flags: Option<u8>,
    pub end_edges_offset: u32,
    /// Zero-copy `MorphFillStyles`..`EndEdges` slice for Layer 3 (`afdec-vg`).
    pub morph_data: PayloadSlice,
    /// Bitmap `CharacterId`s extracted from `MORPHFILLSTYLEARRAY` (excluding `0` and `0xFFFF`).
    pub initial_bitmap_refs: Vec<CharacterId>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DefineScalingGridTag {
    pub character_id: CharacterId,
    pub splitter: Rect,
}

// ============================================================================
// Text & Font Tags
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DefineTextTag {
    pub has_alpha: bool,
    pub id: CharacterId,
    pub bounds: Rect,
    pub matrix: Matrix2D,
    pub glyph_bits: u8,
    pub advance_bits: u8,
    pub records: Vec<TextRecord>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextRecord {
    /// Upper 4 bits of the record flags byte (standard SWF is `0x80`).
    pub raw_flags_hi: u8,
    pub font_id: Option<CharacterId>,
    pub color: Option<Rgba>,
    pub x_offset: Option<i16>,
    pub y_offset: Option<i16>,
    pub text_height: Option<u16>,
    pub glyphs: Vec<GlyphEntry>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GlyphEntry {
    pub glyph_index: u32,
    pub glyph_advance: i32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DefineEditTextTag {
    pub id: CharacterId,
    pub bounds: Rect,
    pub word_wrap: bool,
    pub multiline: bool,
    pub password: bool,
    pub read_only: bool,
    pub auto_size: bool,
    pub no_select: bool,
    pub border: bool,
    pub was_static: bool,
    pub html: bool,
    pub use_outlines: bool,
    pub font_id: Option<CharacterId>,
    pub font_class: Option<SwfString>,
    pub font_height: Option<u16>,
    pub text_color: Option<Rgba>,
    pub max_length: Option<u16>,
    pub layout: Option<EditTextLayout>,
    pub variable_name: SwfString,
    pub initial_text: Option<SwfString>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EditTextLayout {
    pub align: u8,
    pub left_margin: u16,
    pub right_margin: u16,
    pub indent: u16,
    pub leading: i16,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DefineFontTag {
    pub id: CharacterId,
    pub offset_table: Vec<u16>,
    pub glyph_shapes_data: PayloadSlice,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DefineFontInfoTag {
    pub is_v2: bool,
    pub font_id: CharacterId,
    pub font_name_bytes: Vec<u8>,
    pub flags: u8,
    pub language_code: Option<u8>,
    pub code_table: Vec<u16>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DefineFont2Tag {
    pub is_v3: bool,
    pub id: CharacterId,
    /// Raw font flags byte (bit `0x80` HasLayout preserved independently of `layout.is_some()`
    /// to support Adobe's unflagged layout table quirk losslessly).
    pub flags: u8,
    pub language_code: u8,
    pub font_name_bytes: Vec<u8>,
    pub num_glyphs: u16,
    /// `true` when `num_glyphs == 0` yet `CodeTableOffset` is present in the stream.
    pub has_empty_code_table_offset: bool,
    pub offset_table: Vec<u32>,
    pub code_table_offset: u32,
    pub glyph_shapes_data: PayloadSlice,
    pub code_table: Vec<u16>,
    pub layout: Option<FontLayout>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FontLayout {
    pub ascent: i16,
    pub descent: i16,
    pub leading: i16,
    pub advance_table: Vec<i16>,
    pub bounds_table: Vec<Rect>,
    pub kerning_table: Vec<KerningRecord>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KerningRecord {
    pub code1: u16,
    pub code2: u16,
    pub adjustment: i16,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DefineFontAlignZonesTag {
    pub font_id: CharacterId,
    pub flags: u8,
    pub zones: Vec<FontZoneRecord>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FontZoneRecord {
    pub zone_data: Vec<(u16, u16)>,
    pub zone_mask: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CsmTextSettingsTag {
    pub text_id: CharacterId,
    pub flags: u8,
    pub thickness_bits: u32,
    pub sharpness_bits: u32,
    pub reserved: u8,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DefineFontNameTag {
    pub font_id: CharacterId,
    pub font_name: SwfString,
    pub font_copyright: SwfString,
}

// ============================================================================
// Interactive & Component Tags
// ============================================================================

/// Recursive span-preserving `DefineSprite` (Tag 39) (`docs/spec/01` §3.3).
#[derive(Debug, Clone)]
pub struct DefineSpriteTag {
    pub id: CharacterId,
    pub frame_count: u16,
    /// Nested `TagSlot`s whose `TagOrigin` spans point directly into the top-level `RawSwfBuffer`.
    pub sub_tags: Vec<TagSlot>,
    /// Indicates whether any sub-tag inside this sprite was mutated.
    pub sub_tags_dirty: bool,
    /// Optional non-standard trailing bytes after the sprite's `End(0)` tag.
    pub trailing_bytes: Option<PayloadSlice>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DefineButtonTag {
    pub id: CharacterId,
    pub characters: Vec<ButtonRecord>,
    pub actions: PayloadSlice,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ButtonRecord {
    pub flags: u8,
    pub character_id: CharacterId,
    pub depth: u16,
    pub matrix: Matrix2D,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DefineButton2Tag {
    pub id: CharacterId,
    pub flags: u8,
    pub characters: Vec<ButtonRecord2>,
    pub actions: Vec<ButtonCondAction>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ButtonRecord2 {
    pub flags: u8,
    pub character_id: CharacterId,
    pub depth: u16,
    pub matrix: Matrix2D,
    pub color_transform: ColorTransform,
    pub filter_list: Option<Vec<SwfFilter>>,
    pub blend_mode: Option<BlendMode>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ButtonCondAction {
    pub conditions: u16,
    pub action_bytes: PayloadSlice,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DefineButtonCxformTag {
    pub button_id: CharacterId,
    pub color_transforms: Vec<ColorTransform>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DefineButtonSoundTag {
    pub button_id: CharacterId,
    pub over_up_to_idle: Option<(CharacterId, SoundInfo)>,
    pub idle_to_over_up: Option<(CharacterId, SoundInfo)>,
    pub over_up_to_over_down: Option<(CharacterId, SoundInfo)>,
    pub over_down_to_over_up: Option<(CharacterId, SoundInfo)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SoundInfo {
    pub flags: u8,
    pub in_point: Option<u32>,
    pub out_point: Option<u32>,
    pub loop_count: Option<u16>,
    pub envelope: Option<Vec<SoundEnvelopePoint>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SoundEnvelopePoint {
    pub pos44: u32,
    pub left_level: u16,
    pub right_level: u16,
}

// ============================================================================
// Asset Linking & Bitmap Tags
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssetExport {
    pub id: CharacterId,
    pub name: SwfString,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportAssetsTag {
    pub exports: Vec<AssetExport>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportAssetsTag {
    pub is_v2: bool,
    pub url: SwfString,
    /// Present iff `is_v2 == true` (typically `(1, 0)`).
    pub v2_reserved: Option<(u8, u8)>,
    pub imports: Vec<AssetExport>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SymbolClassTag {
    pub symbols: Vec<AssetExport>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DefineBinaryDataTag {
    pub id: CharacterId,
    pub reserved: u32,
    pub data: PayloadSlice,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DefineBitsTag {
    pub id: CharacterId,
    pub jpeg_data: PayloadSlice,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DefineBitsJpeg2Tag {
    pub id: CharacterId,
    pub image_data: PayloadSlice,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DefineBitsJpeg3Tag {
    pub id: CharacterId,
    pub image_data: PayloadSlice,
    pub bitmap_alpha_data: PayloadSlice,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DefineBitsJpeg4Tag {
    pub id: CharacterId,
    pub deblock_param: u16,
    pub image_data: PayloadSlice,
    pub bitmap_alpha_data: PayloadSlice,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DefineBitsLosslessTag {
    pub has_alpha: bool,
    pub id: CharacterId,
    pub bitmap_format: u8,
    pub width: u16,
    pub height: u16,
    /// Present iff `bitmap_format == 3` (`actual_entries = value as usize + 1`).
    pub bitmap_color_table_size: Option<u8>,
    pub zlib_bitmap_data: PayloadSlice,
}

// ============================================================================
// Dual-VM Script Tags
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DoInitActionTag {
    pub sprite_id: CharacterId,
    pub actions: PayloadSlice,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DoAbc2Tag {
    pub flags: u32,
    pub name: SwfString,
    pub abc_data: PayloadSlice,
}

// ============================================================================
// Tier-2 Opaque Tag Lightweight Metadata Inspector
// ============================================================================

/// Lightweight metadata extracted on demand from Tier-2 `Opaque` tags without re-encoding them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OpaqueTagMeta {
    DefineSound {
        id: CharacterId,
        format: u8,
        rate: u8,
        is_16bit: bool,
        is_stereo: bool,
        sample_count: u32,
    },
    DefineVideoStream {
        id: CharacterId,
        num_frames: u16,
        width: u16,
        height: u16,
        codec_id: u8,
    },
    DefineFont4 {
        id: CharacterId,
        flags: u8,
        name: SwfString,
    },
}

impl OpaqueTagMeta {
    /// Inspects header metadata of a Tier-2 opaque tag payload if recognized.
    pub fn inspect(code: u16, bytes: &[u8]) -> Option<Self> {
        match code {
            tag_code::DEFINE_SOUND if bytes.len() >= 7 => {
                let id = CharacterId(u16::from_le_bytes([bytes[0], bytes[1]]));
                let flags = bytes[2];
                let sample_count = u32::from_le_bytes([bytes[3], bytes[4], bytes[5], bytes[6]]);
                Some(Self::DefineSound {
                    id,
                    format: flags >> 4,
                    rate: (flags >> 2) & 0x03,
                    is_16bit: (flags & 0x02) != 0,
                    is_stereo: (flags & 0x01) != 0,
                    sample_count,
                })
            }
            tag_code::DEFINE_VIDEO_STREAM if bytes.len() >= 10 => {
                let id = CharacterId(u16::from_le_bytes([bytes[0], bytes[1]]));
                let num_frames = u16::from_le_bytes([bytes[2], bytes[3]]);
                let width = u16::from_le_bytes([bytes[4], bytes[5]]);
                let height = u16::from_le_bytes([bytes[6], bytes[7]]);
                let codec_id = bytes[9];
                Some(Self::DefineVideoStream {
                    id,
                    num_frames,
                    width,
                    height,
                    codec_id,
                })
            }
            tag_code::DEFINE_FONT4 if bytes.len() >= 3 => {
                let id = CharacterId(u16::from_le_bytes([bytes[0], bytes[1]]));
                let flags = bytes[2];
                let rem = &bytes[3..];
                let name = match rem.iter().position(|&b| b == 0) {
                    Some(nul) => SwfString::from_raw_bytes(&rem[..nul], true),
                    None => SwfString::from_raw_bytes(rem, false),
                };
                Some(Self::DefineFont4 { id, flags, name })
            }
            _ => None,
        }
    }
}
