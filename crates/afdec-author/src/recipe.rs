//! Replayable Semantic Edit Recipe & Multi-Signal Drift-Resistant Relocation Engine
//! (`crates/afdec-author/src/recipe.rs` — P2-1 & P2-2).
//!
//! Provides:
//! - [`SemanticPatchRecipe`]: strongly-typed, self-contained JSON-serializable edit script with
//!   **zero raw constant-pool `u30` indices, zero raw bytecode offsets, and zero fixed `CharacterId`s**.
//! - [`extract_recipe`]: diffs `base: &WorkspaceGraph` vs `modified: &WorkspaceGraph` across AVM2
//!   (AS3 classes, surgical single-method edits, trait additions/removals, method wrappers, and
//!   value-matched constant patches), AVM1 (AS2 script units & constant patches), `Afdec-VG`
//!   vector/text/button specs, `DefineScalingGrid` 9-slice splitters, linkages, timelines, and
//!   bitmap/binary assets, attaching rich [`SemanticTargetAnchor`]s and logical symbol cross-references.
//! - [`relocate_recipe`] / [`relocate_recipe_with_options`]: multi-signal weighted scoring +
//!   minimum-confidence & tie-disambiguation gates against an updated game [`WorkspaceGraph`]
//!   (rejecting low-confidence or ambiguous candidates with explicit diagnostics rather than
//!   silently mis-patching).
//! - [`apply_recipe_to_graph`]: CoW topological replay with logical `CharacterId` remapping,
//!   parameterized intent variable substitution (e.g. `{"old_capacity": 30, "new_capacity": 60}`),
//!   and mandatory Layer 0 (`verify_container`) + Layer 1 (`SymbolClass` / `TimelineModel`) +
//!   Layer 2 (`avmplus` `verify_abc` / `verify_cluster`) static verification.

use crate::error::AuthorError;
use afdec_avm1::action::{Action as Avm1Action, PushValue as Avm1PushValue};
use afdec_avm1::cluster::extract_clusters_from_swf;
use afdec_avm1::lift::decompile_cluster_entry;
use afdec_avm1::{
    button_cond, compile_and_write_entry, compile_as2_program, parse_as2_program, As2Item,
    CompileOptions as Avm1CompileOptions, EventSpec, EventTrigger,
};
use afdec_avm2::codec::{emit_abc, write_abc_to_swf, AbcEmitOptions};
use afdec_avm2::compile::compile_parsed_method_with_options;
use afdec_avm2::lift::{extract_qname_parts, lift_class, lift_method};
use afdec_avm2::op::{decode_instructions, Avm2Op, RelocCode, RelocInstr};
use afdec_avm2::pool::{ConstantKind, MultinameInfo, NamespaceKind};
use afdec_avm2::printer::{print_compilation_unit, print_method_decl};
use afdec_avm2::{
    compile_unit_with_options, inspect_class_binding, parse_method_decl, verify_abc,
    AbcFileSnapshot, Avm2CompileOptions, ClassMember, CompilationUnit, Expr, MethodDecl,
    MethodKind, PackageDecl, PropName, PropQualifier, Stmt, TopLevelDecl, TraitData, TraitInfo,
    TypeRef,
};
use afdec_core::{
    AbcId, AfdecUri, As2Target, CharacterId, CodeUri, Diagnostic, MovieId, RectPx, SymbolUri,
    TagSlotId, TrackId, VerifyReport,
};
use afdec_graph::{
    canonical_as2_unit_fingerprint, canonical_as3_class_fingerprint,
    canonical_as3_method_fingerprint, canonical_asset_fingerprint, canonical_timeline_fingerprint,
    canonical_timeline_track_fingerprint, canonical_visual_fingerprint, compute_symbol_bounds,
    ConstantSelector, ConstantValue, MethodWrapMode, MovieSnapshot, StructuralPatchOp, SymbolEntry,
    SymbolKind, TimelineLifter, TimelineTrack, TrackKeyframe, WorkspaceGraph, XrefEdgeKind,
    XrefNodeId,
};
use afdec_swf::tag::{
    AssetExport, ButtonCondAction, DefineBinaryDataTag, DefineBitsJpeg2Tag, DefineBitsJpeg3Tag,
    DefineBitsJpeg4Tag, DefineBitsLosslessTag, DefineBitsTag, DefineScalingGridTag,
    DefineSpriteTag, DoAbc2Tag, DoInitActionTag, ExportAssetsTag, SymbolClassTag,
};
use afdec_swf::{
    compress_zlib_payload, decompress_zlib_payload, tag_code, verify_container, PayloadSlice,
    SwfString, TagPayload, TagSlot, TypedTag,
};
use afdec_vg::{VgButtonChild, VgFill, VgFontRef, VgLayer, VisualAssetSpec};
use blake3::Hasher;
use rustc_hash::{FxHashMap, FxHashSet};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// Current schema version string for [`SemanticPatchRecipe`].
pub const SEMANTIC_RECIPE_SCHEMA_VERSION: &str = "afdec.semantic_recipe.v1";

const DEFAULT_MIN_CONFIDENCE: f64 = 0.65;
const DEFAULT_MIN_DISAMBIGUATION_MARGIN: f64 = 0.08;

/// Logical, `CharacterId`-independent symbol identifier scoped within a [`SemanticPatchRecipe`].
pub type LogicalSymbolId = String;

/// Scalar or string parameter value used for parameterized intent substitution in recipes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum RecipeParamValue {
    Int(i64),
    Float(f64),
    Bool(bool),
    String(String),
}

impl RecipeParamValue {
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(v) => Some(*v),
            Self::Float(f) if f.is_finite() && f.fract() == 0.0 => Some(*f as i64),
            _ => None,
        }
    }

    pub fn to_constant_value(&self, template_kind: &ConstantValue) -> Result<ConstantValue, AuthorError> {
        match (template_kind, self) {
            (ConstantValue::Int(_), Self::Int(v)) => i32::try_from(*v)
                .map(ConstantValue::Int)
                .map_err(|_| AuthorError::InvalidSpec(format!("int parameter {v} overflows i32"))),
            (ConstantValue::Uint(_), Self::Int(v)) => u32::try_from(*v)
                .map(ConstantValue::Uint)
                .map_err(|_| AuthorError::InvalidSpec(format!("uint parameter {v} overflows u32"))),
            (ConstantValue::Number(_), Self::Int(v)) => Ok(ConstantValue::Number(*v as f64)),
            (ConstantValue::Number(_), Self::Float(f)) => Ok(ConstantValue::Number(*f)),
            (ConstantValue::String(_), Self::String(s)) => Ok(ConstantValue::String(s.clone())),
            (ConstantValue::String(_), other) => Ok(ConstantValue::String(other.to_source_literal())),
            (ConstantValue::Bool(_), Self::Bool(b)) => Ok(ConstantValue::Bool(*b)),
            (_, Self::Int(v)) => i32::try_from(*v)
                .map(ConstantValue::Int)
                .map_err(|_| AuthorError::InvalidSpec(format!("int parameter {v} overflows i32"))),
            (_, Self::Float(f)) => Ok(ConstantValue::Number(*f)),
            (_, Self::Bool(b)) => Ok(ConstantValue::Bool(*b)),
            (_, Self::String(s)) => Ok(ConstantValue::String(s.clone())),
        }
    }

    pub fn to_source_literal(&self) -> String {
        match self {
            Self::Int(v) => v.to_string(),
            Self::Float(f) => {
                if f.fract() == 0.0 {
                    format!("{f:.1}")
                } else {
                    f.to_string()
                }
            }
            Self::Bool(b) => b.to_string(),
            Self::String(s) => format!(
                "\"{}\"",
                s.replace('\\', "\\\\")
                    .replace('"', "\\\"")
                    .replace('\n', "\\n")
                    .replace('\r', "\\r")
            ),
        }
    }
}

/// Descriptive metadata and default intent parameters attached to a [`SemanticPatchRecipe`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RecipeMetadata {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub description: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub author: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub source_version: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub parameters: BTreeMap<String, RecipeParamValue>,
}

impl Default for RecipeMetadata {
    fn default() -> Self {
        Self {
            name: "unnamed_recipe".to_owned(),
            description: None,
            author: None,
            source_version: None,
            parameters: BTreeMap::new(),
        }
    }
}

impl RecipeMetadata {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            ..Self::default()
        }
    }

    pub fn with_description(mut self, desc: impl Into<String>) -> Self {
        self.description = Some(desc.into());
        self
    }

    pub fn with_source_version(mut self, version: impl Into<String>) -> Self {
        self.source_version = Some(version.into());
        self
    }

    pub fn with_param(mut self, key: impl Into<String>, value: RecipeParamValue) -> Self {
        self.parameters.insert(key.into(), value);
        self
    }

    pub fn with_int_param(mut self, key: impl Into<String>, value: i64) -> Self {
        self.parameters
            .insert(key.into(), RecipeParamValue::Int(value));
        self
    }
}

// ============================================================================
// Multi-Signal Drift-Resistant Semantic Target Anchors
// ============================================================================

/// Semantic anchor identifying a target `.swf` movie within a single- or multi-SWF workspace.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct MovieTargetAnchor {
    pub preferred_alias: String,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub rel_path_stem: Option<String>,
    pub vm: afdec_graph::VmKind,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub document_class: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub signature_names: Vec<String>,
}

/// Kind of code member addressed by a [`CodeTargetAnchor`].
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum CodeMemberKind {
    As3Class,
    As3Constructor,
    As3ClassInit,
    As3Method,
    As3Getter,
    As3Setter,
    As3Slot,
    As3Const,
    As2Unit,
}

/// Structural AVM1 script entrypoint kind (independent of raw `CharacterId` numbers).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum As2UnitAnchorKind {
    RootFrameAction,
    RootClipEvent,
    SymbolInit,
    SymbolFrameAction,
    SymbolClipEvent,
    ButtonCond,
}

/// Drift-resistant multi-signal code anchor (zero raw `u30` constant-pool indices, zero raw
/// bytecode offsets, zero raw `CharacterId`s).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct CodeTargetAnchor {
    pub movie_anchor: MovieTargetAnchor,
    pub member_kind: CodeMemberKind,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub class_qname: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub member_name: Option<String>,
    #[serde(default)]
    pub is_static: bool,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub as2_kind: Option<As2UnitAnchorKind>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub owner_symbol: Option<LogicalSymbolId>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub frame: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub action_or_cond_index: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub depth: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub event_name: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub param_types: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub return_or_value_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub min_args: Option<u32>,
    #[serde(default)]
    pub has_rest: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub called_methods: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub read_properties: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub written_properties: Vec<String>,
    pub neighborhood_fingerprint: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub string_literals: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub numeric_literals: Vec<i64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub declared_functions: Vec<String>,
    /// Constant-pool-order- & offset-insensitive canonical semantic hash.
    pub canonical_semantic_hash: String,
}

/// `CharacterId`-independent geometric & visual contour signature of a symbol.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct SymbolGeometrySignature {
    pub layer_count: usize,
    pub primitive_count: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fill_kinds: Vec<String>,
    pub has_stroke: bool,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub bitmap_dimensions: Option<[u16; 2]>,
    pub char_id_free_content_hash: String,
}

/// Drift-resistant multi-signal symbol/scene anchor (zero fixed `CharacterId` numbers).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SymbolTargetAnchor {
    pub movie_anchor: MovieTargetAnchor,
    pub kind: SymbolKind,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub as3_class: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub export_names: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub import_binding: Option<(String, String)>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub child_kind_multiset: Vec<(SymbolKind, usize)>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub child_instance_names: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub parent_hints: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub parent_depths: Vec<u16>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub text_variable_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub text_preview: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub frame_count: Option<u16>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub frame_labels: Vec<(u16, String)>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub bounds_px: Option<RectPx>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub scaling_grid_px: Option<RectPx>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub geometry_signature: Option<SymbolGeometrySignature>,
}

/// Unified semantic target anchor wrapping either a [`CodeTargetAnchor`] or [`SymbolTargetAnchor`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "domain", rename_all = "snake_case")]
pub enum SemanticTargetAnchor {
    Code(Box<CodeTargetAnchor>),
    Symbol(Box<SymbolTargetAnchor>),
}

/// Registration entry in [`SemanticPatchRecipe::symbol_anchors`] binding a [`LogicalSymbolId`]
/// to its multi-signal [`SymbolTargetAnchor`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LogicalSymbolEntry {
    pub logical_id: LogicalSymbolId,
    pub anchor: SymbolTargetAnchor,
}

// ============================================================================
// Declarative Recipe Step Operations (`CharacterId`-Free & Pool-Index-Free)
// ============================================================================

/// Four button state buckets for logical symbol remapping inside [`VisualAssetSpec::SimpleButton`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum VgButtonStateKind {
    Up,
    Over,
    Down,
    Hit,
}

/// Binds an internal symbol reference slot inside a [`VisualAssetSpec`] to a [`LogicalSymbolId`]
/// so zero raw `CharacterId` numbers exist in serialized recipes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "slot", rename_all = "snake_case")]
pub enum VgSymbolRefBinding {
    ShapeLayerFill {
        layer_idx: usize,
        symbol: LogicalSymbolId,
    },
    ShapeLayerStroke {
        layer_idx: usize,
        symbol: LogicalSymbolId,
    },
    MorphStartLayerFill {
        layer_idx: usize,
        symbol: LogicalSymbolId,
    },
    MorphStartLayerStroke {
        layer_idx: usize,
        symbol: LogicalSymbolId,
    },
    MorphEndLayerFill {
        layer_idx: usize,
        symbol: LogicalSymbolId,
    },
    MorphEndLayerStroke {
        layer_idx: usize,
        symbol: LogicalSymbolId,
    },
    EditTextFont {
        symbol: LogicalSymbolId,
    },
    ButtonStateChild {
        state: VgButtonStateKind,
        child_idx: usize,
        symbol: LogicalSymbolId,
    },
}

/// Lossless, `CharacterId`-independent bitmap payload stored in a recipe.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "encoding", rename_all = "snake_case")]
pub enum BitmapAssetPayload {
    /// Uncompressed lossless SWF bitmap buffer (`DefineBitsLossless` / `DefineBitsLossless2`).
    LosslessRaw {
        has_alpha: bool,
        bitmap_format: u8,
        width: u16,
        height: u16,
        #[serde(skip_serializing_if = "Option::is_none", default)]
        color_table_size: Option<u8>,
        raw_pixels_b64: String,
    },
    /// Straight RGBA8 pixels (`width * height * 4` bytes, encoded into `DefineBitsLossless2` on apply).
    Rgba8 {
        width: u16,
        height: u16,
        rgba_b64: String,
    },
    /// Lossless JPEG tag preservation (`DefineBits`, `DefineBitsJpeg2/3/4`).
    JpegRaw {
        variant: u8,
        #[serde(skip_serializing_if = "Option::is_none", default)]
        deblock_param: Option<u16>,
        image_b64: String,
        #[serde(skip_serializing_if = "Option::is_none", default)]
        alpha_b64: Option<String>,
    },
}

/// Surgical, `TrackId`-free and `CharacterId`-free timeline delta operation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum DeclarativeTimelineOp {
    SetFrameCount {
        frame_count: u16,
    },
    AddFrameLabel {
        frame: u16,
        name: String,
        is_anchor: bool,
    },
    RemoveFrameLabel {
        frame: u16,
        name: String,
    },
    /// Inserts or replaces a child instance track at `(depth, start_frame..=end_frame)` using `LogicalSymbolId`.
    UpsertTrack {
        depth: u16,
        child_symbol: LogicalSymbolId,
        #[serde(skip_serializing_if = "Option::is_none", default)]
        class_name: Option<String>,
        #[serde(default)]
        has_image: bool,
        #[serde(skip_serializing_if = "Option::is_none", default)]
        instance_name: Option<String>,
        start_frame: u16,
        end_frame: u16,
        #[serde(skip_serializing_if = "Option::is_none", default)]
        clip_depth: Option<u16>,
        keyframes: Vec<TrackKeyframe>,
    },
    /// Updates attributes/keyframes of an existing track matched by `(depth, start_frame)` (or `match_instance_name`).
    UpdateTrack {
        depth: u16,
        start_frame: u16,
        #[serde(skip_serializing_if = "Option::is_none", default)]
        match_instance_name: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none", default)]
        new_child_symbol: Option<LogicalSymbolId>,
        #[serde(skip_serializing_if = "Option::is_none", default)]
        new_instance_name: Option<Option<String>>,
        #[serde(skip_serializing_if = "Option::is_none", default)]
        new_end_frame: Option<u16>,
        #[serde(skip_serializing_if = "Option::is_none", default)]
        new_clip_depth: Option<Option<u16>>,
        keyframes: Vec<TrackKeyframe>,
    },
    /// Removes an existing track matched by `(depth, start_frame)` (verifying optional child/name hint).
    RemoveTrack {
        depth: u16,
        start_frame: u16,
        #[serde(skip_serializing_if = "Option::is_none", default)]
        instance_name: Option<String>,
    },
}

/// Declarative semantic mutation operation inside a [`RecipeStep`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RecipeStepOp {
    /// Creates a new bitmap symbol and binds it to `logical_id`.
    CreateBitmapAsset {
        logical_id: LogicalSymbolId,
        movie_anchor: MovieTargetAnchor,
        payload: BitmapAssetPayload,
    },
    /// Replaces an existing bitmap symbol identified by `target_symbol`.
    ReplaceBitmapAsset {
        target_symbol: LogicalSymbolId,
        payload: BitmapAssetPayload,
    },
    /// Creates a new `DefineBinaryData` symbol and binds it to `logical_id`.
    CreateBinaryAsset {
        logical_id: LogicalSymbolId,
        movie_anchor: MovieTargetAnchor,
        reserved: u32,
        data_b64: String,
    },
    /// Replaces an existing `DefineBinaryData` symbol identified by `target_symbol`.
    ReplaceBinaryAsset {
        target_symbol: LogicalSymbolId,
        reserved: u32,
        data_b64: String,
    },
    /// Creates a new `Afdec-VG` visual symbol (`Shape`, `MorphShape`, `EditText`, `SimpleButton`).
    CreateVisualVg {
        logical_id: LogicalSymbolId,
        movie_anchor: MovieTargetAnchor,
        spec: VisualAssetSpec,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        vg_symbol_bindings: Vec<VgSymbolRefBinding>,
        #[serde(default = "default_true")]
        planar_weld: bool,
    },
    /// Updates an existing `Afdec-VG` visual symbol (including 9-slice `VgShapeSpec.scaling_grid`).
    WriteVisualVg {
        target_symbol: LogicalSymbolId,
        spec: VisualAssetSpec,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        vg_symbol_bindings: Vec<VgSymbolRefBinding>,
        #[serde(default = "default_true")]
        planar_weld: bool,
    },
    /// Creates a new empty `DefineSprite` container and binds it to `logical_id`.
    CreateSprite {
        logical_id: LogicalSymbolId,
        movie_anchor: MovieTargetAnchor,
        frame_count: u16,
    },
    /// Configures `SymbolClass`, `ExportAssets`, and/or `DefineScalingGrid` on `target_symbol`.
    ConfigureSymbol {
        target_symbol: LogicalSymbolId,
        #[serde(skip_serializing_if = "Option::is_none", default)]
        set_as3_class: Option<Option<String>>,
        #[serde(skip_serializing_if = "Option::is_none", default)]
        set_export_names: Option<Vec<String>>,
        #[serde(skip_serializing_if = "Option::is_none", default)]
        set_scaling_grid_px: Option<Option<RectPx>>,
    },
    /// Applies declarative timeline mutations on `target_symbol` (`Stage` or `DefineSprite`).
    MutateTimeline {
        target_symbol: LogicalSymbolId,
        ops: Vec<DeclarativeTimelineOp>,
    },
    /// Deletes an unreferenced symbol identified by `target_symbol`.
    DeleteSymbol {
        target_symbol: LogicalSymbolId,
    },
    /// Compiles a brand-new AS3 class/interface compilation unit into `movie_anchor`.
    CompileNewAs3Class {
        movie_anchor: MovieTargetAnchor,
        class_qname: String,
        source: String,
        #[serde(skip_serializing_if = "Option::is_none", default)]
        parameterized_source: Option<String>,
    },
    /// Surgically adds a field/const/method/getter/setter trait to an existing AS3 class.
    AddAs3Trait {
        target_class: Box<CodeTargetAnchor>,
        member_source: String,
        #[serde(skip_serializing_if = "Option::is_none", default)]
        parameterized_source: Option<String>,
    },
    /// Surgically removes a trait from an existing AS3 class.
    RemoveAs3Trait {
        target_class: Box<CodeTargetAnchor>,
        member_name: String,
        #[serde(skip_serializing_if = "Option::is_none", default)]
        is_static: Option<bool>,
    },
    /// Wraps an existing AS3 method (`Around` / `Before` / `After`) while preserving the target version's body.
    WrapAs3Method {
        target_method: Box<CodeTargetAnchor>,
        mode: MethodWrapMode,
        #[serde(skip_serializing_if = "Option::is_none", default)]
        parameterized_body: Option<String>,
    },
    /// Patches scalar/string constant(s) by semantic value match (never raw bytecode offset!) on an AS3 member/method or AS2 unit.
    PatchConstant {
        target_code: Box<CodeTargetAnchor>,
        expected: ConstantValue,
        new_value: ConstantValue,
        #[serde(skip_serializing_if = "Option::is_none", default)]
        occurrence: Option<usize>,
        #[serde(skip_serializing_if = "Option::is_none", default)]
        expected_param: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none", default)]
        new_value_param: Option<String>,
    },
    /// Surgically compiles a single modified AS3 method (`Method` / `Getter` / `Setter` / `constructor` / `cinit`).
    WriteAs3Method {
        target_method: Box<CodeTargetAnchor>,
        source: String,
        #[serde(skip_serializing_if = "Option::is_none", default)]
        parameterized_source: Option<String>,
    },
    /// Compiles a whole AS3 class declaration (used when class inheritance/interfaces/flags changed).
    WriteAs3Class {
        target_class: Box<CodeTargetAnchor>,
        source: String,
        #[serde(skip_serializing_if = "Option::is_none", default)]
        parameterized_source: Option<String>,
    },
    /// Compiles a modified AVM1 (`Afdec-AS2`) script unit.
    WriteAs2Unit {
        target_unit: Box<CodeTargetAnchor>,
        source: String,
        #[serde(skip_serializing_if = "Option::is_none", default)]
        parameterized_source: Option<String>,
    },
    /// Synthesizes a brand-new AVM1 frame action, `DoInitAction`, or button condition handler.
    CreateAs2Unit {
        movie_anchor: MovieTargetAnchor,
        as2_kind: As2UnitAnchorKind,
        #[serde(skip_serializing_if = "Option::is_none", default)]
        owner_symbol: Option<LogicalSymbolId>,
        #[serde(skip_serializing_if = "Option::is_none", default)]
        frame: Option<u16>,
        #[serde(skip_serializing_if = "Option::is_none", default)]
        action_or_cond_index: Option<u32>,
        source: String,
        #[serde(skip_serializing_if = "Option::is_none", default)]
        parameterized_source: Option<String>,
    },
}

const fn default_true() -> bool {
    true
}

/// Single declarative step inside a [`SemanticPatchRecipe`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RecipeStep {
    pub step_id: String,
    pub description: String,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub target_anchor: Option<SemanticTargetAnchor>,
    pub op: RecipeStepOp,
}

/// Replayable, version-drift-resistant, JSON-serializable compound semantic edit script.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SemanticPatchRecipe {
    pub schema_version: String,
    pub metadata: RecipeMetadata,
    pub symbol_anchors: Vec<LogicalSymbolEntry>,
    pub steps: Vec<RecipeStep>,
}

impl SemanticPatchRecipe {
    /// Serializes this recipe to formatted JSON.
    pub fn to_json_pretty(&self) -> Result<String, AuthorError> {
        serde_json::to_string_pretty(self)
            .map_err(|e| AuthorError::InvalidSpec(format!("failed to serialize recipe JSON: {e}")))
    }

    /// Deserializes a [`SemanticPatchRecipe`] from JSON and validates drift-resistance invariants.
    pub fn from_json_str(json: &str) -> Result<Self, AuthorError> {
        let recipe: Self = serde_json::from_str(json).map_err(|e| {
            AuthorError::InvalidSpec(format!("failed to deserialize recipe JSON: {e}"))
        })?;
        recipe.validate_invariants()?;
        Ok(recipe)
    }

    /// Validates internal logical-symbol referential integrity and drift-resistance invariants.
    pub fn validate_invariants(&self) -> Result<(), AuthorError> {
        let mut known_symbols: FxHashSet<&str> = FxHashSet::default();
        for entry in &self.symbol_anchors {
            if entry.logical_id.trim().is_empty() {
                return Err(AuthorError::InvalidSpec(
                    "symbol_anchors contains an empty logical_id".to_owned(),
                ));
            }
            if !known_symbols.insert(entry.logical_id.as_str()) {
                return Err(AuthorError::InvalidSpec(format!(
                    "duplicate logical symbol id `{}` in symbol_anchors",
                    entry.logical_id
                )));
            }
        }
        for step in &self.steps {
            match &step.op {
                RecipeStepOp::CreateBitmapAsset { logical_id, .. }
                | RecipeStepOp::CreateBinaryAsset { logical_id, .. }
                | RecipeStepOp::CreateVisualVg { logical_id, .. }
                | RecipeStepOp::CreateSprite { logical_id, .. } => {
                    if !known_symbols.insert(logical_id.as_str()) {
                        return Err(AuthorError::InvalidSpec(format!(
                            "duplicate created logical symbol id `{logical_id}` in step `{}`",
                            step.step_id
                        )));
                    }
                }
                _ => {}
            }
        }
        let check_sym = |sym_id: &str, step_id: &str| -> Result<(), AuthorError> {
            if !known_symbols.contains(sym_id) {
                return Err(AuthorError::InvalidSpec(format!(
                    "step `{step_id}` references unknown logical symbol `{sym_id}`"
                )));
            }
            Ok(())
        };
        for step in &self.steps {
            match &step.op {
                RecipeStepOp::ReplaceBitmapAsset { target_symbol, .. }
                | RecipeStepOp::ReplaceBinaryAsset { target_symbol, .. }
                | RecipeStepOp::ConfigureSymbol { target_symbol, .. }
                | RecipeStepOp::DeleteSymbol { target_symbol } => {
                    check_sym(target_symbol, &step.step_id)?;
                }
                RecipeStepOp::CreateVisualVg {
                    vg_symbol_bindings, ..
                } => {
                    for b in vg_symbol_bindings {
                        check_sym(vg_binding_symbol(b), &step.step_id)?;
                    }
                }
                RecipeStepOp::WriteVisualVg {
                    target_symbol,
                    vg_symbol_bindings,
                    ..
                } => {
                    check_sym(target_symbol, &step.step_id)?;
                    for b in vg_symbol_bindings {
                        check_sym(vg_binding_symbol(b), &step.step_id)?;
                    }
                }
                RecipeStepOp::MutateTimeline { target_symbol, ops } => {
                    check_sym(target_symbol, &step.step_id)?;
                    for op in ops {
                        match op {
                            DeclarativeTimelineOp::UpsertTrack { child_symbol, .. } => {
                                check_sym(child_symbol, &step.step_id)?;
                            }
                            DeclarativeTimelineOp::UpdateTrack {
                                new_child_symbol: Some(cs),
                                ..
                            } => {
                                check_sym(cs, &step.step_id)?;
                            }
                            _ => {}
                        }
                    }
                }
                RecipeStepOp::CreateAs2Unit {
                    owner_symbol: Some(sym),
                    ..
                } => {
                    check_sym(sym, &step.step_id)?;
                }
                _ => {}
            }
        }
        Ok(())
    }
}

// ============================================================================
// Relocation Plan & Execution Report Types
// ============================================================================

/// Options controlling [`relocate_recipe_with_options`] and [`apply_recipe_to_graph`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RecipeApplyOptions {
    /// Minimum normalized multi-signal confidence score (`0.0..=1.0`, default `0.65`).
    pub min_confidence: f64,
    /// Minimum score margin required between top-1 and top-2 candidates (default `0.08`).
    pub min_disambiguation_margin: f64,
    /// Optional runtime intent parameter overrides (e.g. `{"old_capacity": 30, "new_capacity": 60}`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub parameters: BTreeMap<String, RecipeParamValue>,
}

impl Default for RecipeApplyOptions {
    fn default() -> Self {
        Self {
            min_confidence: DEFAULT_MIN_CONFIDENCE,
            min_disambiguation_margin: DEFAULT_MIN_DISAMBIGUATION_MARGIN,
            parameters: BTreeMap::new(),
        }
    }
}

impl RecipeApplyOptions {
    pub fn with_param(mut self, key: impl Into<String>, value: RecipeParamValue) -> Self {
        self.parameters.insert(key.into(), value);
        self
    }

    pub fn with_int_param(mut self, key: impl Into<String>, value: i64) -> Self {
        self.parameters
            .insert(key.into(), RecipeParamValue::Int(value));
        self
    }

    pub fn with_thresholds(mut self, min_confidence: f64, min_margin: f64) -> Self {
        self.min_confidence = min_confidence.clamp(0.05, 1.0);
        self.min_disambiguation_margin = min_margin.clamp(0.0, 1.0);
        self
    }
}

/// Relocation resolution details for a single [`LogicalSymbolId`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RelocatedSymbolBinding {
    pub logical_id: LogicalSymbolId,
    pub resolved_uri: SymbolUri,
    pub movie_alias: String,
    pub character_id: CharacterId,
    pub confidence: f64,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub runner_up_confidence: Option<f64>,
    pub matched_signals: Vec<String>,
}

/// Relocation resolution details for a single [`RecipeStep`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RelocatedStepTarget {
    pub step_id: String,
    pub target_movie: String,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub resolved_uri: Option<AfdecUri>,
    pub confidence: f64,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub runner_up_confidence: Option<f64>,
    pub matched_signals: Vec<String>,
}

/// Complete, statically disambiguated relocation plan produced by [`relocate_recipe`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RelocatedRecipePlan {
    pub recipe_name: String,
    pub effective_parameters: BTreeMap<String, RecipeParamValue>,
    pub symbol_bindings: BTreeMap<LogicalSymbolId, RelocatedSymbolBinding>,
    pub step_targets: Vec<RelocatedStepTarget>,
    pub execution_order: Vec<usize>,
}

/// Summary of a single executed step in [`RecipeExecutionReport`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ExecutedRecipeStepSummary {
    pub step_id: String,
    pub resolved_target: String,
    pub detail: String,
}

/// Full execution and multi-layer static verification report returned by [`apply_recipe_to_graph`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RecipeExecutionReport {
    pub plan: RelocatedRecipePlan,
    pub allocated_symbols: BTreeMap<LogicalSymbolId, SymbolUri>,
    pub executed_steps: Vec<ExecutedRecipeStepSummary>,
    pub touched_movies: Vec<String>,
    pub verify_report: VerifyReport,
}

// ============================================================================
// 1. Recipe Extractor: `extract_recipe(base, modified, meta)`
// ============================================================================

struct SymbolAnchorBuilder<'a> {
    base_ws: &'a WorkspaceGraph,
    mod_ws: &'a WorkspaceGraph,
    existing_map: FxHashMap<(MovieId, CharacterId), LogicalSymbolId>,
    created_map: FxHashMap<(MovieId, CharacterId), LogicalSymbolId>,
    entries: Vec<LogicalSymbolEntry>,
    next_existing: usize,
}

impl<'a> SymbolAnchorBuilder<'a> {
    fn new(base_ws: &'a WorkspaceGraph, mod_ws: &'a WorkspaceGraph) -> Self {
        Self {
            base_ws,
            mod_ws,
            existing_map: FxHashMap::default(),
            created_map: FxHashMap::default(),
            entries: Vec::new(),
            next_existing: 1,
        }
    }

    fn register_created(&mut self, mod_mid: MovieId, mod_cid: CharacterId, logical_id: LogicalSymbolId) {
        self.created_map.insert((mod_mid, mod_cid), logical_id);
    }

    fn ensure_base_symbol(&mut self, base_mid: MovieId, base_cid: CharacterId) -> Result<LogicalSymbolId, AuthorError> {
        if let Some(existing) = self.existing_map.get(&(base_mid, base_cid)) {
            return Ok(existing.clone());
        }
        let base_movie = self.base_ws.movies.get(&base_mid).ok_or_else(|| {
            AuthorError::InvalidSpec(format!("missing base MovieId({})", base_mid.0))
        })?;
        let lid = if base_cid.is_stage() {
            format!("sym_{}_stage", sanitize_id_fragment(&base_movie.alias))
        } else {
            let id = format!("sym_{}", self.next_existing);
            self.next_existing += 1;
            id
        };
        let anchor = build_symbol_target_anchor(self.base_ws, base_movie, base_cid)?;
        self.existing_map.insert((base_mid, base_cid), lid.clone());
        self.entries.push(LogicalSymbolEntry {
            logical_id: lid.clone(),
            anchor,
        });
        Ok(lid)
    }

    /// Resolves a `(mod_mid, mod_cid)` referenced in `modified` to either a newly created
    /// `LogicalSymbolId` or an anchored `base` `LogicalSymbolId`.
    fn resolve_modified_symbol_ref(
        &mut self,
        base_mid: MovieId,
        mod_mid: MovieId,
        mod_cid: CharacterId,
    ) -> Result<LogicalSymbolId, AuthorError> {
        if let Some(created) = self.created_map.get(&(mod_mid, mod_cid)) {
            return Ok(created.clone());
        }
        let base_movie = self.base_ws.movies.get(&base_mid).ok_or_else(|| {
            AuthorError::InvalidSpec(format!("missing base MovieId({})", base_mid.0))
        })?;
        if mod_cid.is_stage() || base_movie.symbols.contains_key(&mod_cid) {
            return self.ensure_base_symbol(base_mid, mod_cid);
        }
        let mod_movie = &self.mod_ws.movies[&mod_mid];
        Err(AuthorError::InvalidSpec(format!(
            "modified movie `{}` references CharacterId({}) which is neither in base nor created",
            mod_movie.alias, mod_cid.0
        )))
    }
}

/// Extracts a drift-resistant [`SemanticPatchRecipe`] by comparing `base` and `modified`.
pub fn extract_recipe(
    base: &WorkspaceGraph,
    modified: &WorkspaceGraph,
    meta: RecipeMetadata,
) -> Result<SemanticPatchRecipe, AuthorError> {
    let mut sym_builder = SymbolAnchorBuilder::new(base, modified);
    let mut steps: Vec<RecipeStep> = Vec::new();
    let mut next_new_sym = 1usize;
    let mut next_step = 1usize;

    let mut alloc_step_id = || {
        let id = format!("step_{next_step:03}");
        next_step += 1;
        id
    };

    // Pair movies across `base` and `modified` by alias in deterministic `modified.movie_order`.
    for &mod_mid in &modified.movie_order {
        let mod_movie = &modified.movies[&mod_mid];
        let base_mid = base.movie_id_by_alias(&mod_movie.alias)?;
        let base_movie = &base.movies[&base_mid];
        let movie_anchor = build_movie_target_anchor(base_movie);

        // --------------------------------------------------------------------
        // Pass A: Pre-register all newly created symbols (`cid` new or kind-replaced)
        // --------------------------------------------------------------------
        let mut mod_cids: Vec<CharacterId> = mod_movie.symbols.keys().copied().collect();
        mod_cids.sort_unstable();

        let mut created_cids: Vec<(CharacterId, SymbolKind, LogicalSymbolId)> = Vec::new();
        for &cid in &mod_cids {
            let mod_kind = mod_movie.symbols[&cid].kind;
            let is_new = match base_movie.symbols.get(&cid) {
                None => true,
                Some(be) => be.kind != mod_kind,
            };
            if is_new {
                let lid = format!("new_sym_{next_new_sym}");
                next_new_sym += 1;
                sym_builder.register_created(mod_mid, cid, lid.clone());
                created_cids.push((cid, mod_kind, lid));
            }
        }

        // Emit creation steps for newly created symbols (assets & shapes first, sprites + timelines, buttons)
        for &(cid, kind, ref lid) in &created_cids {
            match kind {
                SymbolKind::Bitmap => {
                    let payload = extract_bitmap_payload(mod_movie, cid)?;
                    steps.push(RecipeStep {
                        step_id: alloc_step_id(),
                        description: format!(
                            "Create bitmap asset `{lid}` in `{}`",
                            mod_movie.alias
                        ),
                        target_anchor: None,
                        op: RecipeStepOp::CreateBitmapAsset {
                            logical_id: lid.clone(),
                            movie_anchor: movie_anchor.clone(),
                            payload,
                        },
                    });
                }
                SymbolKind::BinaryData => {
                    let (reserved, data_b64) = extract_binary_payload(mod_movie, cid)?;
                    steps.push(RecipeStep {
                        step_id: alloc_step_id(),
                        description: format!(
                            "Create binary data asset `{lid}` in `{}`",
                            mod_movie.alias
                        ),
                        target_anchor: None,
                        op: RecipeStepOp::CreateBinaryAsset {
                            logical_id: lid.clone(),
                            movie_anchor: movie_anchor.clone(),
                            reserved,
                            data_b64,
                        },
                    });
                }
                SymbolKind::Shape
                | SymbolKind::MorphShape
                | SymbolKind::EditText
                | SymbolKind::Button => {
                    let sym_uri = SymbolUri::from_id(&mod_movie.alias, cid);
                    let mut spec = modified.read_vg(&sym_uri)?;
                    let bindings = dehydrate_vg_spec_symbols(
                        &mut spec,
                        base_mid,
                        mod_mid,
                        &mut sym_builder,
                    )?;
                    steps.push(RecipeStep {
                        step_id: alloc_step_id(),
                        description: format!(
                            "Create {:?} visual symbol `{lid}` in `{}`",
                            kind, mod_movie.alias
                        ),
                        target_anchor: None,
                        op: RecipeStepOp::CreateVisualVg {
                            logical_id: lid.clone(),
                            movie_anchor: movie_anchor.clone(),
                            spec,
                            vg_symbol_bindings: bindings,
                            planar_weld: false,
                        },
                    });
                }
                SymbolKind::Sprite => {
                    let fc = mod_movie
                        .timelines
                        .get(&cid)
                        .map(|t| t.frame_count)
                        .unwrap_or(1);
                    steps.push(RecipeStep {
                        step_id: alloc_step_id(),
                        description: format!(
                            "Create DefineSprite `{lid}` ({fc} frame(s)) in `{}`",
                            mod_movie.alias
                        ),
                        target_anchor: None,
                        op: RecipeStepOp::CreateSprite {
                            logical_id: lid.clone(),
                            movie_anchor: movie_anchor.clone(),
                            frame_count: fc,
                        },
                    });
                }
                other => {
                    return Err(AuthorError::InvalidSpec(format!(
                        "creating new symbol kind `{other:?}` in recipe extraction is unsupported"
                    )));
                }
            }

            // Configure bindings / scaling grid on newly created symbol if present
            let new_cls = mod_movie.as3_symbol_bindings.get(&cid).cloned();
            let new_exps = mod_movie.as2_exports.get(&cid).cloned().unwrap_or_default();
            let new_grid = if kind != SymbolKind::Shape {
                mod_movie.scaling_grids.get(&cid).map(|r| r.to_px())
            } else {
                None
            };
            if new_cls.is_some() || !new_exps.is_empty() || new_grid.is_some() {
                steps.push(RecipeStep {
                    step_id: alloc_step_id(),
                    description: format!("Configure bindings/scaling-grid on `{lid}`"),
                    target_anchor: None,
                    op: RecipeStepOp::ConfigureSymbol {
                        target_symbol: lid.clone(),
                        set_as3_class: new_cls.map(Some),
                        set_export_names: (!new_exps.is_empty()).then_some(new_exps),
                        set_scaling_grid_px: new_grid.map(Some),
                    },
                });
            }

            if kind == SymbolKind::Sprite {
                if let Some(mod_tl) = mod_movie.timelines.get(&cid) {
                    let tl_ops = diff_timelines_declarative(
                        None,
                        mod_tl,
                        base_mid,
                        mod_mid,
                        &mut sym_builder,
                    )?;
                    if !tl_ops.is_empty() {
                        steps.push(RecipeStep {
                            step_id: alloc_step_id(),
                            description: format!("Populate timeline tracks on new sprite `{lid}`"),
                            target_anchor: None,
                            op: RecipeStepOp::MutateTimeline {
                                target_symbol: lid.clone(),
                                ops: tl_ops,
                            },
                        });
                    }
                }
            }
        }

        // --------------------------------------------------------------------
        // Pass B: Diff existing symbols (Stage + persisted CharacterIds)
        // --------------------------------------------------------------------
        // 1. Stage bindings & timeline
        let base_doc_cls = base_movie.as3_symbol_bindings.get(&CharacterId::STAGE);
        let mod_doc_cls = mod_movie.as3_symbol_bindings.get(&CharacterId::STAGE);
        if base_doc_cls != mod_doc_cls {
            let stage_lid = sym_builder.ensure_base_symbol(base_mid, CharacterId::STAGE)?;
            let anchor = find_symbol_anchor(&sym_builder.entries, &stage_lid);
            steps.push(RecipeStep {
                step_id: alloc_step_id(),
                description: format!("Update root document_class binding on `{}`", mod_movie.alias),
                target_anchor: anchor.map(|a| SemanticTargetAnchor::Symbol(Box::new(a))),
                op: RecipeStepOp::ConfigureSymbol {
                    target_symbol: stage_lid,
                    set_as3_class: Some(mod_doc_cls.cloned()),
                    set_export_names: None,
                    set_scaling_grid_px: None,
                },
            });
        }
        if let (Some(base_stage_tl), Some(mod_stage_tl)) = (
            base_movie.timelines.get(&CharacterId::STAGE),
            mod_movie.timelines.get(&CharacterId::STAGE),
        ) {
            if canonical_timeline_fingerprint(base_stage_tl)
                != canonical_timeline_fingerprint(mod_stage_tl)
            {
                let stage_lid = sym_builder.ensure_base_symbol(base_mid, CharacterId::STAGE)?;
                let tl_ops = diff_timelines_declarative(
                    Some(base_stage_tl),
                    mod_stage_tl,
                    base_mid,
                    mod_mid,
                    &mut sym_builder,
                )?;
                if !tl_ops.is_empty() {
                    let anchor = find_symbol_anchor(&sym_builder.entries, &stage_lid);
                    steps.push(RecipeStep {
                        step_id: alloc_step_id(),
                        description: format!("Mutate Stage timeline in `{}`", mod_movie.alias),
                        target_anchor: anchor.map(|a| SemanticTargetAnchor::Symbol(Box::new(a))),
                        op: RecipeStepOp::MutateTimeline {
                            target_symbol: stage_lid,
                            ops: tl_ops,
                        },
                    });
                }
            }
        }

        // 2. Existing non-stage symbols
        for &cid in &mod_cids {
            let Some(base_entry) = base_movie.symbols.get(&cid) else {
                continue;
            };
            let mod_entry = &mod_movie.symbols[&cid];
            if base_entry.kind != mod_entry.kind {
                // Kind was replaced (handled as delete + create if needed)
                continue;
            }
            let kind = mod_entry.kind;
            let base_sym_uri = SymbolUri::from_id(&base_movie.alias, cid);
            let mod_sym_uri = SymbolUri::from_id(&mod_movie.alias, cid);

            // Visual / Asset payload comparison
            match kind {
                SymbolKind::Shape
                | SymbolKind::MorphShape
                | SymbolKind::EditText
                | SymbolKind::Button => {
                    let b_fp = canonical_visual_fingerprint(base, &base_sym_uri)?;
                    let m_fp = canonical_visual_fingerprint(modified, &mod_sym_uri)?;
                    if b_fp != m_fp {
                        let lid = sym_builder.ensure_base_symbol(base_mid, cid)?;
                        let mut spec = modified.read_vg(&mod_sym_uri)?;
                        let vg_bindings = dehydrate_vg_spec_symbols(
                            &mut spec,
                            base_mid,
                            mod_mid,
                            &mut sym_builder,
                        )?;
                        let anchor = find_symbol_anchor(&sym_builder.entries, &lid);
                        steps.push(RecipeStep {
                            step_id: alloc_step_id(),
                            description: format!(
                                "Update {:?} visual geometry `{lid}` in `{}`",
                                kind, mod_movie.alias
                            ),
                            target_anchor: anchor
                                .map(|a| SemanticTargetAnchor::Symbol(Box::new(a))),
                            op: RecipeStepOp::WriteVisualVg {
                                target_symbol: lid,
                                spec,
                                vg_symbol_bindings: vg_bindings,
                                planar_weld: false,
                            },
                        });
                    }
                }
                SymbolKind::Bitmap => {
                    if canonical_asset_fingerprint(base_movie, cid)
                        != canonical_asset_fingerprint(mod_movie, cid)
                    {
                        let lid = sym_builder.ensure_base_symbol(base_mid, cid)?;
                        let payload = extract_bitmap_payload(mod_movie, cid)?;
                        let anchor = find_symbol_anchor(&sym_builder.entries, &lid);
                        steps.push(RecipeStep {
                            step_id: alloc_step_id(),
                            description: format!("Replace bitmap asset `{lid}`"),
                            target_anchor: anchor
                                .map(|a| SemanticTargetAnchor::Symbol(Box::new(a))),
                            op: RecipeStepOp::ReplaceBitmapAsset {
                                target_symbol: lid,
                                payload,
                            },
                        });
                    }
                }
                SymbolKind::BinaryData => {
                    if canonical_asset_fingerprint(base_movie, cid)
                        != canonical_asset_fingerprint(mod_movie, cid)
                    {
                        let lid = sym_builder.ensure_base_symbol(base_mid, cid)?;
                        let (reserved, data_b64) = extract_binary_payload(mod_movie, cid)?;
                        let anchor = find_symbol_anchor(&sym_builder.entries, &lid);
                        steps.push(RecipeStep {
                            step_id: alloc_step_id(),
                            description: format!("Replace binary asset `{lid}`"),
                            target_anchor: anchor
                                .map(|a| SemanticTargetAnchor::Symbol(Box::new(a))),
                            op: RecipeStepOp::ReplaceBinaryAsset {
                                target_symbol: lid,
                                reserved,
                                data_b64,
                            },
                        });
                    }
                }
                _ => {}
            }

            // SymbolClass, ExportAssets, and (for non-Shape) DefineScalingGrid changes
            let b_cls = base_movie.as3_symbol_bindings.get(&cid);
            let m_cls = mod_movie.as3_symbol_bindings.get(&cid);
            let b_exps = base_movie
                .as2_exports
                .get(&cid)
                .cloned()
                .unwrap_or_default();
            let m_exps = mod_movie
                .as2_exports
                .get(&cid)
                .cloned()
                .unwrap_or_default();
            let b_grid = base_movie.scaling_grids.get(&cid).copied();
            let m_grid = mod_movie.scaling_grids.get(&cid).copied();
            let grid_changed = kind != SymbolKind::Shape && b_grid != m_grid;

            if b_cls != m_cls || b_exps != m_exps || grid_changed {
                let lid = sym_builder.ensure_base_symbol(base_mid, cid)?;
                let anchor = find_symbol_anchor(&sym_builder.entries, &lid);
                steps.push(RecipeStep {
                    step_id: alloc_step_id(),
                    description: format!(
                        "Configure linkage/9-slice grid on symbol `{lid}` in `{}`",
                        mod_movie.alias
                    ),
                    target_anchor: anchor.map(|a| SemanticTargetAnchor::Symbol(Box::new(a))),
                    op: RecipeStepOp::ConfigureSymbol {
                        target_symbol: lid,
                        set_as3_class: (b_cls != m_cls).then(|| m_cls.cloned()),
                        set_export_names: (b_exps != m_exps).then_some(m_exps),
                        set_scaling_grid_px: grid_changed.then(|| m_grid.map(|r| r.to_px())),
                    },
                });
            }

            // Sprite Timeline changes
            if kind == SymbolKind::Sprite {
                if let (Some(b_tl), Some(m_tl)) = (
                    base_movie.timelines.get(&cid),
                    mod_movie.timelines.get(&cid),
                ) {
                    if canonical_timeline_fingerprint(b_tl) != canonical_timeline_fingerprint(m_tl)
                    {
                        let lid = sym_builder.ensure_base_symbol(base_mid, cid)?;
                        let tl_ops = diff_timelines_declarative(
                            Some(b_tl),
                            m_tl,
                            base_mid,
                            mod_mid,
                            &mut sym_builder,
                        )?;
                        if !tl_ops.is_empty() {
                            let anchor = find_symbol_anchor(&sym_builder.entries, &lid);
                            steps.push(RecipeStep {
                                step_id: alloc_step_id(),
                                description: format!(
                                    "Mutate DefineSprite timeline `{lid}` in `{}`",
                                    mod_movie.alias
                                ),
                                target_anchor: anchor
                                    .map(|a| SemanticTargetAnchor::Symbol(Box::new(a))),
                                op: RecipeStepOp::MutateTimeline {
                                    target_symbol: lid,
                                    ops: tl_ops,
                                },
                            });
                        }
                    }
                }
            }
        }

        // 3. Deleted symbols
        let mut base_cids: Vec<CharacterId> = base_movie.symbols.keys().copied().collect();
        base_cids.sort_unstable();
        for cid in base_cids {
            if !mod_movie.symbols.contains_key(&cid) {
                let lid = sym_builder.ensure_base_symbol(base_mid, cid)?;
                let anchor = find_symbol_anchor(&sym_builder.entries, &lid);
                steps.push(RecipeStep {
                    step_id: alloc_step_id(),
                    description: format!("Delete symbol `{lid}` from `{}`", base_movie.alias),
                    target_anchor: anchor.map(|a| SemanticTargetAnchor::Symbol(Box::new(a))),
                    op: RecipeStepOp::DeleteSymbol { target_symbol: lid },
                });
            }
        }

        // --------------------------------------------------------------------
        // Pass C: Diff AVM2 (AS3) Classes, Traits, Constants & Methods
        // --------------------------------------------------------------------
        extract_as3_movie_steps(
            base,
            base_movie,
            mod_movie,
            &movie_anchor,
            &meta.parameters,
            &mut alloc_step_id,
            &mut steps,
        )?;

        // --------------------------------------------------------------------
        // Pass D: Diff AVM1 (AS2) Script Units
        // --------------------------------------------------------------------
        extract_as2_movie_steps(
            base,
            base_movie,
            mod_movie,
            &movie_anchor,
            &meta.parameters,
            &mut sym_builder,
            &mut alloc_step_id,
            &mut steps,
        )?;
    }

    let recipe = SemanticPatchRecipe {
        schema_version: SEMANTIC_RECIPE_SCHEMA_VERSION.to_owned(),
        metadata: meta,
        symbol_anchors: sym_builder.entries,
        steps,
    };
    recipe.validate_invariants()?;
    Ok(recipe)
}

// ============================================================================
// 2. Multi-Signal Relocation Engine: `relocate_recipe`
// ============================================================================

/// Relocates all symbol and code targets in `recipe` against `target_ws` using default safety
/// thresholds (`min_confidence = 0.65`, `min_disambiguation_margin = 0.08`).
pub fn relocate_recipe(
    recipe: &SemanticPatchRecipe,
    target_ws: &WorkspaceGraph,
) -> Result<RelocatedRecipePlan, AuthorError> {
    relocate_recipe_with_options(recipe, target_ws, &RecipeApplyOptions::default())
}

/// Relocates all symbol and code targets in `recipe` against `target_ws` with explicit options.
pub fn relocate_recipe_with_options(
    recipe: &SemanticPatchRecipe,
    target_ws: &WorkspaceGraph,
    opts: &RecipeApplyOptions,
) -> Result<RelocatedRecipePlan, AuthorError> {
    recipe.validate_invariants()?;
    let effective_parameters = merge_parameters(&recipe.metadata.parameters, &opts.parameters);

    // 1. Relocate all existing `symbol_anchors` first (so AS2 symbol-owned units & timelines can
    //    consume relocated `CharacterId`s).
    let mut symbol_bindings: BTreeMap<LogicalSymbolId, RelocatedSymbolBinding> = BTreeMap::new();
    for entry in &recipe.symbol_anchors {
        let target_mid = relocate_movie_anchor(&entry.anchor.movie_anchor, target_ws, opts)?;
        let target_movie = &target_ws.movies[&target_mid];
        let binding = relocate_single_symbol_anchor(
            &entry.logical_id,
            &entry.anchor,
            target_ws,
            target_movie,
            opts,
        )?;
        symbol_bindings.insert(entry.logical_id.clone(), binding);
    }

    // 2. Pre-resolve target movie aliases for intra-recipe newly created symbols, then relocate every step target.
    let mut created_symbol_movies: FxHashMap<LogicalSymbolId, String> = FxHashMap::default();
    for step in &recipe.steps {
        match &step.op {
            RecipeStepOp::CreateBitmapAsset {
                logical_id,
                movie_anchor,
                ..
            }
            | RecipeStepOp::CreateBinaryAsset {
                logical_id,
                movie_anchor,
                ..
            }
            | RecipeStepOp::CreateVisualVg {
                logical_id,
                movie_anchor,
                ..
            }
            | RecipeStepOp::CreateSprite {
                logical_id,
                movie_anchor,
                ..
            } => {
                let mid = relocate_movie_anchor(movie_anchor, target_ws, opts)?;
                created_symbol_movies
                    .insert(logical_id.clone(), target_ws.movies[&mid].alias.clone());
            }
            _ => {}
        }
    }

    let mut step_targets = Vec::with_capacity(recipe.steps.len());
    for step in &recipe.steps {
        let relocated = relocate_single_step(
            step,
            target_ws,
            &symbol_bindings,
            &created_symbol_movies,
            &effective_parameters,
            opts,
        )?;
        step_targets.push(relocated);
    }

    // 3. Compute deterministic topological execution order across phases:
    //    0: CreateBitmapAsset / CreateBinaryAsset / ReplaceBitmapAsset / ReplaceBinaryAsset
    //    1: CreateVisualVg (non-Button)
    //    2: CreateSprite
    //    3: CreateVisualVg (SimpleButton)
    //    4: CompileNewAs3Class
    //    5: AddAs3Trait
    //    6: WriteAs3Class / WriteAs3Method / WrapAs3Method / PatchConstant / WriteAs2Unit / CreateAs2Unit
    //    7: RemoveAs3Trait
    //    8: WriteVisualVg / ConfigureSymbol / MutateTimeline
    //    9: DeleteSymbol
    let mut execution_order: Vec<usize> = (0..recipe.steps.len()).collect();
    execution_order.sort_by_key(|&idx| (step_phase_rank(&recipe.steps[idx].op), idx));

    Ok(RelocatedRecipePlan {
        recipe_name: recipe.metadata.name.clone(),
        effective_parameters,
        symbol_bindings,
        step_targets,
        execution_order,
    })
}

fn step_phase_rank(op: &RecipeStepOp) -> u8 {
    match op {
        RecipeStepOp::CreateBitmapAsset { .. }
        | RecipeStepOp::CreateBinaryAsset { .. }
        | RecipeStepOp::ReplaceBitmapAsset { .. }
        | RecipeStepOp::ReplaceBinaryAsset { .. } => 0,
        RecipeStepOp::CreateVisualVg { spec, .. } => match spec {
            VisualAssetSpec::SimpleButton(_) => 3,
            _ => 1,
        },
        RecipeStepOp::CreateSprite { .. } => 2,
        RecipeStepOp::CompileNewAs3Class { .. } => 4,
        RecipeStepOp::AddAs3Trait { .. } => 5,
        RecipeStepOp::WriteAs3Class { .. }
        | RecipeStepOp::WriteAs3Method { .. }
        | RecipeStepOp::WrapAs3Method { .. }
        | RecipeStepOp::PatchConstant { .. }
        | RecipeStepOp::WriteAs2Unit { .. }
        | RecipeStepOp::CreateAs2Unit { .. } => 6,
        RecipeStepOp::RemoveAs3Trait { .. } => 7,
        RecipeStepOp::WriteVisualVg { .. }
        | RecipeStepOp::ConfigureSymbol { .. }
        | RecipeStepOp::MutateTimeline { .. } => 8,
        RecipeStepOp::DeleteSymbol { .. } => 9,
    }
}

// ============================================================================
// 3. Compound Applicator & Static Verification Gate: `apply_recipe_to_graph`
// ============================================================================

/// Relocates `recipe` onto a CoW clone of `target_ws`, substitutes intent parameters, rewrites all
/// inter-step `LogicalSymbolId -> CharacterId` bindings, applies all steps in topological order,
/// and enforces full Layer 0 + Layer 1 + Layer 2 static verification before returning.
pub fn apply_recipe_to_graph(
    recipe: &SemanticPatchRecipe,
    target_ws: &WorkspaceGraph,
    opts: &RecipeApplyOptions,
) -> Result<(WorkspaceGraph, RecipeExecutionReport), AuthorError> {
    let plan = relocate_recipe_with_options(recipe, target_ws, opts)?;
    let mut ws = target_ws.clone();

    // Seed runtime `LogicalSymbolId -> (MovieId, CharacterId)` table with relocated existing symbols.
    let mut live_symbols: FxHashMap<LogicalSymbolId, (MovieId, CharacterId)> = FxHashMap::default();
    for (lid, binding) in &plan.symbol_bindings {
        let mid = ws.movie_id_by_alias(&binding.movie_alias)?;
        live_symbols.insert(lid.clone(), (mid, binding.character_id));
    }

    let mut allocated_symbols: BTreeMap<LogicalSymbolId, SymbolUri> = BTreeMap::new();
    let mut executed_steps: Vec<ExecutedRecipeStepSummary> =
        Vec::with_capacity(recipe.steps.len());
    let mut touched_movie_ids: BTreeSet<MovieId> = BTreeSet::new();

    for &step_idx in &plan.execution_order {
        let step = &recipe.steps[step_idx];
        let step_target = &plan.step_targets[step_idx];
        let target_mid = ws.movie_id_by_alias(&step_target.target_movie)?;
        touched_movie_ids.insert(target_mid);

        let (resolved_desc, detail) = execute_single_recipe_step(
            &mut ws,
            step,
            step_target,
            target_mid,
            &plan.effective_parameters,
            &mut live_symbols,
            &mut allocated_symbols,
        )?;
        executed_steps.push(ExecutedRecipeStepSummary {
            step_id: step.step_id.clone(),
            resolved_target: resolved_desc,
            detail,
        });
    }

    // Finalize topology invariants, recompute deterministic hashes, rebuild cross-SWF indices,
    // and run full multi-layer static verification across all touched movies!
    for &mid in &touched_movie_ids {
        let movie_arc = ws.movies.get(&mid).cloned().ok_or_else(|| {
            AuthorError::InvalidSpec(format!("touched MovieId({}) missing", mid.0))
        })?;
        let mut working = (*movie_arc).clone();
        ensure_doabc_before_symbol_class(&mut working);
        reindex_movie_symbols_and_bindings(&mut working);
        working.ensure_root_timeline_define_before_use()?;
        let cids: Vec<CharacterId> = working.symbols.keys().copied().collect();
        for cid in cids {
            working.ensure_define_before_use(cid)?;
        }
        working.recompute_all_entity_hashes();
        ws.movies.insert(mid, Arc::new(working));
    }

    ws.rebuild_cross_swf_indices();

    // Mandatory multi-layer static verification (NEVER bypassed!)
    let verify_report = verify_touched_movies_strict(&ws, &touched_movie_ids);
    if !verify_report.ok {
        return Err(AuthorError::VerificationFailed {
            report: verify_report,
        });
    }

    let touched_movies: Vec<String> = touched_movie_ids
        .iter()
        .filter_map(|m| ws.movies.get(m).map(|mv| mv.alias.clone()))
        .collect();

    Ok((
        ws,
        RecipeExecutionReport {
            plan,
            allocated_symbols,
            executed_steps,
            touched_movies,
            verify_report,
        },
    ))
}

// ============================================================================
// Extraction Internals (Anchors, AS3, AS2, Timelines, VG, Assets)
// ============================================================================

fn build_movie_target_anchor(movie: &MovieSnapshot) -> MovieTargetAnchor {
    let rel_path_stem = movie.rel_path.as_deref().map(|p| {
        let fname = p.rsplit('/').next().unwrap_or(p);
        fname
            .strip_suffix(".swf")
            .or_else(|| fname.strip_suffix(".SWF"))
            .unwrap_or(fname)
            .to_owned()
    });
    let mut sigs: BTreeSet<String> = BTreeSet::new();
    for abc in &movie.abcs {
        for cl in afdec_avm2::list_classes(abc) {
            sigs.insert(cl.qname);
            if sigs.len() >= 24 {
                break;
            }
        }
    }
    for exps in movie.as2_exports.values() {
        for e in exps {
            sigs.insert(e.clone());
            if sigs.len() >= 24 {
                break;
            }
        }
    }
    MovieTargetAnchor {
        preferred_alias: movie.alias.clone(),
        rel_path_stem,
        vm: movie.vm,
        document_class: movie.as3_symbol_bindings.get(&CharacterId::STAGE).cloned(),
        signature_names: sigs.into_iter().collect(),
    }
}

fn build_symbol_target_anchor(
    ws: &WorkspaceGraph,
    movie: &MovieSnapshot,
    cid: CharacterId,
) -> Result<SymbolTargetAnchor, AuthorError> {
    let movie_anchor = build_movie_target_anchor(movie);
    let sym_uri = if cid.is_stage() {
        SymbolUri::stage(&movie.alias)
    } else {
        SymbolUri::from_id(&movie.alias, cid)
    };
    let card = ws.symbol_card(&sym_uri)?;

    // Child kind multiset + child instance names
    let mut kind_counts: BTreeMap<SymbolKind, usize> = BTreeMap::new();
    let mut child_names: BTreeSet<String> = BTreeSet::new();
    for ch in &card.children {
        if let Some(k) = ch.child_kind {
            *kind_counts.entry(k).or_insert(0) += 1;
        }
        if let Some(ref n) = ch.instance_name {
            if !n.is_empty() {
                child_names.insert(n.clone());
            }
        }
    }

    // Parent linkage/stage hints & placement depths
    let mut parent_hints: BTreeSet<String> = BTreeSet::new();
    let mut parent_depths: BTreeSet<u16> = BTreeSet::new();
    for edge in ws.xref.incoming(&XrefNodeId::Symbol(movie.movie_id, cid)) {
        if edge.kind == XrefEdgeKind::Instantiates {
            if let XrefNodeId::Symbol(pmid, pcid) = edge.from {
                if let Some(pm) = ws.movies.get(&pmid) {
                    if pcid.is_stage() {
                        parent_hints.insert("stage".to_owned());
                    } else if let Some(cls) = pm.as3_symbol_bindings.get(&pcid) {
                        parent_hints.insert(cls.clone());
                    } else if let Some(exps) = pm.as2_exports.get(&pcid) {
                        for e in exps {
                            parent_hints.insert(e.clone());
                        }
                    } else {
                        parent_hints.insert(format!(
                            "parent_kind:{:?}",
                            pm.symbols.get(&pcid).map(|s| s.kind)
                        ));
                    }
                    if let Some(tl) = pm.timelines.get(&pcid) {
                        for tr in &tl.tracks {
                            if tr.character_id == cid {
                                parent_depths.insert(tr.depth);
                            }
                        }
                    }
                }
            }
        }
    }

    let (frame_count, frame_labels) = match movie.timelines.get(&cid) {
        Some(tl) => (
            Some(tl.frame_count),
            tl.labels
                .iter()
                .map(|l| (l.frame, l.name.clone()))
                .collect(),
        ),
        None => (None, Vec::new()),
    };

    let text_variable_name = card
        .text_info
        .as_ref()
        .and_then(|t| t.variable_name.clone());
    let text_preview = card
        .text_info
        .as_ref()
        .and_then(|t| t.decoded_text.clone().or_else(|| t.initial_text.clone()));

    let import_binding = movie.imports.get(&cid).cloned();
    let geometry_signature = compute_symbol_geometry_signature(ws, movie, cid, card.kind);

    Ok(SymbolTargetAnchor {
        movie_anchor,
        kind: card.kind,
        as3_class: card.bindings.as3_class,
        export_names: card.bindings.as2_export_names,
        import_binding,
        child_kind_multiset: kind_counts.into_iter().collect(),
        child_instance_names: child_names.into_iter().collect(),
        parent_hints: parent_hints.into_iter().collect(),
        parent_depths: parent_depths.into_iter().collect(),
        text_variable_name,
        text_preview,
        frame_count,
        frame_labels,
        bounds_px: card.bounds_twips.map(RectPx::from_rect_twips),
        scaling_grid_px: card.scaling_grid_twips.map(RectPx::from_rect_twips),
        geometry_signature,
    })
}

fn compute_symbol_geometry_signature(
    ws: &WorkspaceGraph,
    movie: &MovieSnapshot,
    cid: CharacterId,
    kind: SymbolKind,
) -> Option<SymbolGeometrySignature> {
    if cid.is_stage() {
        return None;
    }
    let sym_uri = SymbolUri::from_id(&movie.alias, cid);
    let mut h = Hasher::new();
    h.update(b"afdec.recipe.sym_geom.v1:");
    serde_json::to_writer(&mut h, &kind).ok()?;

    let mut layer_count = 0usize;
    let mut primitive_count = 0usize;
    let mut fill_kinds_set = BTreeSet::new();
    let mut has_stroke = false;
    let mut bitmap_dimensions = None;

    match kind {
        SymbolKind::Shape | SymbolKind::MorphShape | SymbolKind::EditText | SymbolKind::Button => {
            if let Ok(mut spec) = ws.read_vg(&sym_uri) {
                // Zero out all embedded CharacterIds before hashing so fingerprint is 100% CharacterId-invariant!
                scrub_vg_spec_char_ids(&mut spec, &mut layer_count, &mut primitive_count, &mut fill_kinds_set, &mut has_stroke);
                let _ = serde_json::to_writer(&mut h, &spec);
            }
        }
        SymbolKind::Bitmap => {
            if let Ok(payload) = extract_bitmap_payload(movie, cid) {
                bitmap_dimensions = match &payload {
                    BitmapAssetPayload::LosslessRaw { width, height, .. }
                    | BitmapAssetPayload::Rgba8 { width, height, .. } => Some([*width, *height]),
                    BitmapAssetPayload::JpegRaw { .. } => {
                        let mut visited = FxHashSet::default();
                        compute_symbol_bounds(
                            movie,
                            cid,
                            &ws.movies,
                            &ws.resolved_imports,
                            &mut visited,
                        )
                        .map(|r| {
                            let px = r.to_px();
                            [px.w.round() as u16, px.h.round() as u16]
                        })
                    }
                };
                let _ = serde_json::to_writer(&mut h, &payload);
            }
        }
        SymbolKind::BinaryData => {
            if let Ok((res, b64)) = extract_binary_payload(movie, cid) {
                h.update(&res.to_le_bytes());
                h.update(b64.as_bytes());
            }
        }
        SymbolKind::Sprite => {
            if let Some(tl) = movie.timelines.get(&cid) {
                h.update(&tl.frame_count.to_le_bytes());
                let _ = serde_json::to_writer(&mut h, &tl.labels);
                // Hash track depths, instance names, and keyframe matrices without child CharacterIds
                h.update(&(tl.tracks.len() as u64).to_le_bytes());
                for tr in &tl.tracks {
                    let child_k = movie.symbols.get(&tr.character_id).map(|s| s.kind);
                    let _ = serde_json::to_writer(
                        &mut h,
                        &(
                            tr.depth,
                            child_k,
                            &tr.instance_name,
                            tr.start_frame,
                            tr.end_frame,
                            &tr.keyframes,
                        ),
                    );
                }
            }
        }
        _ => {
            if let Some(ent) = movie.symbols.get(&cid) {
                if let Some(slot) = movie.container.tags.get(ent.tag_index) {
                    h.update(&slot.code.to_le_bytes());
                }
            }
        }
    }

    Some(SymbolGeometrySignature {
        layer_count,
        primitive_count,
        fill_kinds: fill_kinds_set.into_iter().collect(),
        has_stroke,
        bitmap_dimensions,
        char_id_free_content_hash: h.finalize().to_hex().to_string(),
    })
}

fn scrub_vg_spec_char_ids(
    spec: &mut VisualAssetSpec,
    layer_count: &mut usize,
    primitive_count: &mut usize,
    fill_kinds: &mut BTreeSet<String>,
    has_stroke: &mut bool,
) {
    let mut inspect_layers = |layers: &mut [VgLayer]| {
        *layer_count += layers.len();
        for layer in layers {
            *primitive_count += layer.primitives.len();
            if let Some(ref mut fill) = layer.fill {
                record_and_scrub_fill(fill, fill_kinds);
            }
            if let Some(ref mut stroke) = layer.stroke {
                *has_stroke = true;
                record_and_scrub_fill(&mut stroke.fill, fill_kinds);
            }
        }
    };
    match spec {
        VisualAssetSpec::Shape(s) => inspect_layers(&mut s.layers),
        VisualAssetSpec::MorphShape(m) => {
            inspect_layers(&mut m.start_layers);
            inspect_layers(&mut m.end_layers);
        }
        VisualAssetSpec::EditText(e) => {
            if let Some(VgFontRef::Embedded { ref mut char_id }) = e.font_ref {
                *char_id = CharacterId(0);
            }
        }
        VisualAssetSpec::SimpleButton(b) => {
            for list in [&mut b.up, &mut b.over, &mut b.down, &mut b.hit] {
                *primitive_count += list.len();
                for ch in list {
                    ch.character_id = CharacterId(0);
                }
            }
        }
    }
}

fn record_and_scrub_fill(fill: &mut VgFill, fill_kinds: &mut BTreeSet<String>) {
    match fill {
        VgFill::Solid { .. } => {
            fill_kinds.insert("solid".to_owned());
        }
        VgFill::LinearGradient { .. } => {
            fill_kinds.insert("linear_gradient".to_owned());
        }
        VgFill::RadialGradient { .. } => {
            fill_kinds.insert("radial_gradient".to_owned());
        }
        VgFill::FocalGradient { .. } => {
            fill_kinds.insert("focal_gradient".to_owned());
        }
        VgFill::Bitmap { bitmap_char_id, .. } => {
            fill_kinds.insert("bitmap".to_owned());
            *bitmap_char_id = CharacterId(0);
        }
    }
}

fn dehydrate_vg_spec_symbols(
    spec: &mut VisualAssetSpec,
    base_mid: MovieId,
    mod_mid: MovieId,
    sym_builder: &mut SymbolAnchorBuilder<'_>,
) -> Result<Vec<VgSymbolRefBinding>, AuthorError> {
    let mut bindings = Vec::new();
    match spec {
        VisualAssetSpec::Shape(s) => {
            for (li, layer) in s.layers.iter_mut().enumerate() {
                if let Some(VgFill::Bitmap { bitmap_char_id, .. }) = &mut layer.fill {
                    let lid = sym_builder.resolve_modified_symbol_ref(
                        base_mid,
                        mod_mid,
                        *bitmap_char_id,
                    )?;
                    *bitmap_char_id = CharacterId(0);
                    bindings.push(VgSymbolRefBinding::ShapeLayerFill {
                        layer_idx: li,
                        symbol: lid,
                    });
                }
                if let Some(ref mut stroke) = layer.stroke {
                    if let VgFill::Bitmap { bitmap_char_id, .. } = &mut stroke.fill {
                        let lid = sym_builder.resolve_modified_symbol_ref(
                            base_mid,
                            mod_mid,
                            *bitmap_char_id,
                        )?;
                        *bitmap_char_id = CharacterId(0);
                        bindings.push(VgSymbolRefBinding::ShapeLayerStroke {
                            layer_idx: li,
                            symbol: lid,
                        });
                    }
                }
            }
        }
        VisualAssetSpec::MorphShape(m) => {
            for (li, layer) in m.start_layers.iter_mut().enumerate() {
                if let Some(VgFill::Bitmap { bitmap_char_id, .. }) = &mut layer.fill {
                    let lid = sym_builder.resolve_modified_symbol_ref(
                        base_mid,
                        mod_mid,
                        *bitmap_char_id,
                    )?;
                    *bitmap_char_id = CharacterId(0);
                    bindings.push(VgSymbolRefBinding::MorphStartLayerFill {
                        layer_idx: li,
                        symbol: lid,
                    });
                }
                if let Some(ref mut stroke) = layer.stroke {
                    if let VgFill::Bitmap { bitmap_char_id, .. } = &mut stroke.fill {
                        let lid = sym_builder.resolve_modified_symbol_ref(
                            base_mid,
                            mod_mid,
                            *bitmap_char_id,
                        )?;
                        *bitmap_char_id = CharacterId(0);
                        bindings.push(VgSymbolRefBinding::MorphStartLayerStroke {
                            layer_idx: li,
                            symbol: lid,
                        });
                    }
                }
            }
            for (li, layer) in m.end_layers.iter_mut().enumerate() {
                if let Some(VgFill::Bitmap { bitmap_char_id, .. }) = &mut layer.fill {
                    let lid = sym_builder.resolve_modified_symbol_ref(
                        base_mid,
                        mod_mid,
                        *bitmap_char_id,
                    )?;
                    *bitmap_char_id = CharacterId(0);
                    bindings.push(VgSymbolRefBinding::MorphEndLayerFill {
                        layer_idx: li,
                        symbol: lid,
                    });
                }
                if let Some(ref mut stroke) = layer.stroke {
                    if let VgFill::Bitmap { bitmap_char_id, .. } = &mut stroke.fill {
                        let lid = sym_builder.resolve_modified_symbol_ref(
                            base_mid,
                            mod_mid,
                            *bitmap_char_id,
                        )?;
                        *bitmap_char_id = CharacterId(0);
                        bindings.push(VgSymbolRefBinding::MorphEndLayerStroke {
                            layer_idx: li,
                            symbol: lid,
                        });
                    }
                }
            }
        }
        VisualAssetSpec::EditText(e) => {
            if let Some(VgFontRef::Embedded { ref mut char_id }) = e.font_ref {
                let lid = sym_builder.resolve_modified_symbol_ref(base_mid, mod_mid, *char_id)?;
                *char_id = CharacterId(0);
                bindings.push(VgSymbolRefBinding::EditTextFont { symbol: lid });
            }
        }
        VisualAssetSpec::SimpleButton(b) => {
            for (state, list) in [
                (VgButtonStateKind::Up, &mut b.up),
                (VgButtonStateKind::Over, &mut b.over),
                (VgButtonStateKind::Down, &mut b.down),
                (VgButtonStateKind::Hit, &mut b.hit),
            ] {
                for (ci, ch) in list.iter_mut().enumerate() {
                    let lid = sym_builder.resolve_modified_symbol_ref(
                        base_mid,
                        mod_mid,
                        ch.character_id,
                    )?;
                    ch.character_id = CharacterId(0);
                    bindings.push(VgSymbolRefBinding::ButtonStateChild {
                        state,
                        child_idx: ci,
                        symbol: lid,
                    });
                }
            }
        }
    }
    Ok(bindings)
}

fn materialize_vg_spec(
    spec: &VisualAssetSpec,
    bindings: &[VgSymbolRefBinding],
    target_mid: MovieId,
    live_symbols: &FxHashMap<LogicalSymbolId, (MovieId, CharacterId)>,
) -> Result<VisualAssetSpec, AuthorError> {
    let mut out = spec.clone();
    for b in bindings {
        let sym_id = vg_binding_symbol(b);
        let &(smid, cid) = live_symbols.get(sym_id).ok_or_else(|| {
            AuthorError::InvalidSpec(format!("unresolved logical symbol `{sym_id}` in VG spec"))
        })?;
        if smid != target_mid {
            return Err(AuthorError::InvalidSpec(format!(
                "cross-movie direct CharacterId reference `{sym_id}` inside VisualAssetSpec requires ImportAssets"
            )));
        }
        match (&mut out, b) {
            (
                VisualAssetSpec::Shape(s),
                VgSymbolRefBinding::ShapeLayerFill { layer_idx, .. },
            ) => {
                if let Some(VgFill::Bitmap { bitmap_char_id, .. }) =
                    s.layers.get_mut(*layer_idx).and_then(|l| l.fill.as_mut())
                {
                    *bitmap_char_id = cid;
                }
            }
            (
                VisualAssetSpec::Shape(s),
                VgSymbolRefBinding::ShapeLayerStroke { layer_idx, .. },
            ) => {
                if let Some(stroke) = s.layers.get_mut(*layer_idx).and_then(|l| l.stroke.as_mut())
                {
                    if let VgFill::Bitmap { bitmap_char_id, .. } = &mut stroke.fill {
                        *bitmap_char_id = cid;
                    }
                }
            }
            (
                VisualAssetSpec::MorphShape(m),
                VgSymbolRefBinding::MorphStartLayerFill { layer_idx, .. },
            ) => {
                if let Some(VgFill::Bitmap { bitmap_char_id, .. }) = m
                    .start_layers
                    .get_mut(*layer_idx)
                    .and_then(|l| l.fill.as_mut())
                {
                    *bitmap_char_id = cid;
                }
            }
            (
                VisualAssetSpec::MorphShape(m),
                VgSymbolRefBinding::MorphStartLayerStroke { layer_idx, .. },
            ) => {
                if let Some(stroke) = m
                    .start_layers
                    .get_mut(*layer_idx)
                    .and_then(|l| l.stroke.as_mut())
                {
                    if let VgFill::Bitmap { bitmap_char_id, .. } = &mut stroke.fill {
                        *bitmap_char_id = cid;
                    }
                }
            }
            (
                VisualAssetSpec::MorphShape(m),
                VgSymbolRefBinding::MorphEndLayerFill { layer_idx, .. },
            ) => {
                if let Some(VgFill::Bitmap { bitmap_char_id, .. }) = m
                    .end_layers
                    .get_mut(*layer_idx)
                    .and_then(|l| l.fill.as_mut())
                {
                    *bitmap_char_id = cid;
                }
            }
            (
                VisualAssetSpec::MorphShape(m),
                VgSymbolRefBinding::MorphEndLayerStroke { layer_idx, .. },
            ) => {
                if let Some(stroke) = m
                    .end_layers
                    .get_mut(*layer_idx)
                    .and_then(|l| l.stroke.as_mut())
                {
                    if let VgFill::Bitmap { bitmap_char_id, .. } = &mut stroke.fill {
                        *bitmap_char_id = cid;
                    }
                }
            }
            (VisualAssetSpec::EditText(e), VgSymbolRefBinding::EditTextFont { .. }) => {
                if let Some(VgFontRef::Embedded { ref mut char_id }) = e.font_ref {
                    *char_id = cid;
                }
            }
            (
                VisualAssetSpec::SimpleButton(btn),
                VgSymbolRefBinding::ButtonStateChild {
                    state, child_idx, ..
                },
            ) => {
                let list: &mut Vec<VgButtonChild> = match state {
                    VgButtonStateKind::Up => &mut btn.up,
                    VgButtonStateKind::Over => &mut btn.over,
                    VgButtonStateKind::Down => &mut btn.down,
                    VgButtonStateKind::Hit => &mut btn.hit,
                };
                if let Some(ch) = list.get_mut(*child_idx) {
                    ch.character_id = cid;
                }
            }
            _ => {}
        }
    }
    Ok(out)
}

fn vg_binding_symbol(b: &VgSymbolRefBinding) -> &str {
    match b {
        VgSymbolRefBinding::ShapeLayerFill { symbol, .. }
        | VgSymbolRefBinding::ShapeLayerStroke { symbol, .. }
        | VgSymbolRefBinding::MorphStartLayerFill { symbol, .. }
        | VgSymbolRefBinding::MorphStartLayerStroke { symbol, .. }
        | VgSymbolRefBinding::MorphEndLayerFill { symbol, .. }
        | VgSymbolRefBinding::MorphEndLayerStroke { symbol, .. }
        | VgSymbolRefBinding::EditTextFont { symbol }
        | VgSymbolRefBinding::ButtonStateChild { symbol, .. } => symbol.as_str(),
    }
}

fn diff_timelines_declarative(
    base_tl_opt: Option<&afdec_graph::TimelineModel>,
    mod_tl: &afdec_graph::TimelineModel,
    base_mid: MovieId,
    mod_mid: MovieId,
    sym_builder: &mut SymbolAnchorBuilder<'_>,
) -> Result<Vec<DeclarativeTimelineOp>, AuthorError> {
    let mut ops = Vec::new();

    if base_tl_opt.map_or(mod_tl.frame_count != 1, |b| b.frame_count != mod_tl.frame_count) {
        ops.push(DeclarativeTimelineOp::SetFrameCount {
            frame_count: mod_tl.frame_count,
        });
    }

    let base_labels: BTreeSet<(u16, String, bool)> = base_tl_opt
        .map(|b| {
            b.labels
                .iter()
                .map(|l| (l.frame, l.name.clone(), l.is_anchor))
                .collect()
        })
        .unwrap_or_default();
    let mod_labels: BTreeSet<(u16, String, bool)> = mod_tl
        .labels
        .iter()
        .map(|l| (l.frame, l.name.clone(), l.is_anchor))
        .collect();
    for (frame, name, _) in base_labels.difference(&mod_labels) {
        ops.push(DeclarativeTimelineOp::RemoveFrameLabel {
            frame: *frame,
            name: name.clone(),
        });
    }
    for (frame, name, is_anchor) in mod_labels.difference(&base_labels) {
        ops.push(DeclarativeTimelineOp::AddFrameLabel {
            frame: *frame,
            name: name.clone(),
            is_anchor: *is_anchor,
        });
    }

    let base_tracks: BTreeMap<(u16, u16), &TimelineTrack> = base_tl_opt
        .map(|b| {
            b.tracks
                .iter()
                .filter(|t| !t.character_id.is_stage())
                .map(|t| ((t.depth, t.start_frame), t))
                .collect()
        })
        .unwrap_or_default();
    let mod_tracks: BTreeMap<(u16, u16), &TimelineTrack> = mod_tl
        .tracks
        .iter()
        .filter(|t| !t.character_id.is_stage())
        .map(|t| ((t.depth, t.start_frame), t))
        .collect();

    // 1. Removed tracks first (frees depths before insertions/updates)
    for (&(depth, start_frame), &b_tr) in &base_tracks {
        if !mod_tracks.contains_key(&(depth, start_frame)) {
            ops.push(DeclarativeTimelineOp::RemoveTrack {
                depth,
                start_frame,
                instance_name: b_tr.instance_name.clone(),
            });
        }
    }

    // 2. Added or modified tracks
    for (&(depth, start_frame), &m_tr) in &mod_tracks {
        match base_tracks.get(&(depth, start_frame)) {
            None => {
                let child_symbol = sym_builder.resolve_modified_symbol_ref(
                    base_mid,
                    mod_mid,
                    m_tr.character_id,
                )?;
                ops.push(DeclarativeTimelineOp::UpsertTrack {
                    depth,
                    child_symbol,
                    class_name: m_tr.class_name.clone(),
                    has_image: m_tr.has_image,
                    instance_name: m_tr.instance_name.clone(),
                    start_frame,
                    end_frame: m_tr.end_frame,
                    clip_depth: m_tr.clip_depth,
                    keyframes: m_tr.keyframes.clone(),
                });
            }
            Some(&b_tr) => {
                if canonical_timeline_track_fingerprint(b_tr)
                    == canonical_timeline_track_fingerprint(m_tr)
                {
                    continue;
                }
                let new_child_symbol = if b_tr.character_id != m_tr.character_id {
                    Some(sym_builder.resolve_modified_symbol_ref(
                        base_mid,
                        mod_mid,
                        m_tr.character_id,
                    )?)
                } else {
                    None
                };
                let new_instance_name =
                    (b_tr.instance_name != m_tr.instance_name).then(|| m_tr.instance_name.clone());
                let new_end_frame = (b_tr.end_frame != m_tr.end_frame).then_some(m_tr.end_frame);
                let new_clip_depth =
                    (b_tr.clip_depth != m_tr.clip_depth).then_some(m_tr.clip_depth);
                ops.push(DeclarativeTimelineOp::UpdateTrack {
                    depth,
                    start_frame,
                    match_instance_name: b_tr.instance_name.clone(),
                    new_child_symbol,
                    new_instance_name,
                    new_end_frame,
                    new_clip_depth,
                    keyframes: m_tr.keyframes.clone(),
                });
            }
        }
    }

    Ok(ops)
}

// ============================================================================
// AS3 Diffing & Anchor Construction
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum As3TraitKeyKind {
    Method,
    Getter,
    Setter,
    SlotOrConst,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct As3MemberKey {
    is_static: bool,
    kind: As3TraitKeyKind,
    name: String,
}

#[allow(clippy::too_many_arguments)]
fn extract_as3_movie_steps(
    base_ws: &WorkspaceGraph,
    base_movie: &MovieSnapshot,
    mod_movie: &MovieSnapshot,
    movie_anchor: &MovieTargetAnchor,
    params: &BTreeMap<String, RecipeParamValue>,
    alloc_step_id: &mut impl FnMut() -> String,
    steps: &mut Vec<RecipeStep>,
) -> Result<(), AuthorError> {
    let mut base_classes: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for (ai, abc) in base_movie.abcs.iter().enumerate() {
        for cl in afdec_avm2::list_classes(abc) {
            base_classes.entry(cl.qname).or_insert((ai, cl.class_idx));
        }
    }
    let mut mod_classes: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for (ai, abc) in mod_movie.abcs.iter().enumerate() {
        for cl in afdec_avm2::list_classes(abc) {
            mod_classes.entry(cl.qname).or_insert((ai, cl.class_idx));
        }
    }

    for (qname, &(mod_ai, mod_ci)) in &mod_classes {
        let mod_abc = &mod_movie.abcs[mod_ai];
        let Some(&(base_ai, base_ci)) = base_classes.get(qname) else {
            // Brand-new AS3 class/interface
            let (mut unit, _) = lift_class(mod_abc, mod_ci)?;
            scrub_as3_unit_pool_anchors(&mut unit);
            let src = print_compilation_unit(&unit);
            let param_src = build_parameterized_source(None, &src, params);
            steps.push(RecipeStep {
                step_id: alloc_step_id(),
                description: format!("Compile new AS3 class `{qname}` into `{}`", mod_movie.alias),
                target_anchor: None,
                op: RecipeStepOp::CompileNewAs3Class {
                    movie_anchor: movie_anchor.clone(),
                    class_qname: qname.clone(),
                    source: src,
                    parameterized_source: param_src,
                },
            });
            continue;
        };

        let base_abc = &base_movie.abcs[base_ai];
        if canonical_as3_class_fingerprint(base_abc, base_ci)
            == canonical_as3_class_fingerprint(mod_abc, mod_ci)
        {
            continue;
        }

        let class_anchor = build_as3_class_anchor(base_ws, base_movie, base_abc, base_ci, qname);

        // Check if inheritance hierarchy or class flags changed
        if as3_class_header_changed(base_abc, base_ci, mod_abc, mod_ci) {
            let (mut base_unit, _) = lift_class(base_abc, base_ci)?;
            scrub_as3_unit_pool_anchors(&mut base_unit);
            let base_src = print_compilation_unit(&base_unit);

            let (mut mod_unit, _) = lift_class(mod_abc, mod_ci)?;
            scrub_as3_unit_pool_anchors(&mut mod_unit);
            let mod_src = print_compilation_unit(&mod_unit);
            let param_src = build_parameterized_source(Some(&base_src), &mod_src, params);
            steps.push(RecipeStep {
                step_id: alloc_step_id(),
                description: format!("Update AS3 class `{qname}` hierarchy/definition"),
                target_anchor: Some(SemanticTargetAnchor::Code(Box::new(class_anchor.clone()))),
                op: RecipeStepOp::WriteAs3Class {
                    target_class: Box::new(class_anchor),
                    source: mod_src,
                    parameterized_source: param_src,
                },
            });
            continue;
        }

        // Surgical member-level decomposition on `qname`!
        let base_members = index_as3_class_traits(base_abc, base_ci);
        let mod_members = index_as3_class_traits(mod_abc, mod_ci);

        // Detect `__afdec_orig_<name>_<n>` bridge traits synthesized by `WrapMethod`!
        let mut wrap_bridges: FxHashMap<As3MemberKey, (String, u32)> = FxHashMap::default();
        let mut bridge_keys_to_skip: FxHashSet<As3MemberKey> = FxHashSet::default();
        for (mkey, mtr) in &mod_members {
            if base_members.contains_key(mkey) {
                continue;
            }
            if let Some(rest) = mkey.name.strip_prefix("__afdec_orig_") {
                if let Some((orig_name, num_str)) = rest.rsplit_once('_') {
                    if num_str.chars().all(|c| c.is_ascii_digit()) {
                        if let Some(bridge_midx) = trait_method_idx(mtr) {
                            let bridge_fp = canonical_as3_method_fingerprint(mod_abc, bridge_midx);
                            // Check if `orig_name` existed in `base` with identical canonical hash!
                            for kind in [
                                As3TraitKeyKind::Method,
                                As3TraitKeyKind::Getter,
                                As3TraitKeyKind::Setter,
                            ] {
                                let target_key = As3MemberKey {
                                    is_static: mkey.is_static,
                                    kind: kind.clone(),
                                    name: orig_name.to_owned(),
                                };
                                if let Some(btr) = base_members.get(&target_key) {
                                    if let Some(b_midx) = trait_method_idx(btr) {
                                        if canonical_as3_method_fingerprint(base_abc, b_midx)
                                            == bridge_fp
                                        {
                                            wrap_bridges.insert(
                                                target_key,
                                                (mkey.name.clone(), bridge_midx),
                                            );
                                            bridge_keys_to_skip.insert(mkey.clone());
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let (mut mod_unit_opt, mut mod_cls_decl_opt) = (None, None);
        let ensure_lifted_mod_unit =
            |u_opt: &mut Option<CompilationUnit>,
             c_opt: &mut Option<afdec_avm2::ClassDecl>|
             -> Result<(), AuthorError> {
                if u_opt.is_none() {
                    let (mut u, _) = lift_class(mod_abc, mod_ci)?;
                    scrub_as3_unit_pool_anchors(&mut u);
                    let cls = u
                        .package
                        .items
                        .iter()
                        .chain(u.out_of_package_items.iter())
                        .find_map(|it| match it {
                            TopLevelDecl::Class(c) => Some(c.clone()),
                            _ => None,
                        });
                    *u_opt = Some(u);
                    *c_opt = cls;
                }
                Ok(())
            };

        // 1. Added traits (fields, consts, methods, getters, setters)
        for (mkey, _mtr) in &mod_members {
            if base_members.contains_key(mkey) || bridge_keys_to_skip.contains(mkey) {
                continue;
            }
            ensure_lifted_mod_unit(&mut mod_unit_opt, &mut mod_cls_decl_opt)?;
            if let Some(ref cls_decl) = mod_cls_decl_opt {
                if let Some(member_src) =
                    print_standalone_as3_class_member(cls_decl, mkey)
                {
                    let param_src = build_parameterized_source(None, &member_src, params);
                    steps.push(RecipeStep {
                        step_id: alloc_step_id(),
                        description: format!(
                            "Add {} `{}` to AS3 class `{qname}`",
                            if mkey.is_static { "static member" } else { "member" },
                            mkey.name
                        ),
                        target_anchor: Some(SemanticTargetAnchor::Code(Box::new(
                            class_anchor.clone(),
                        ))),
                        op: RecipeStepOp::AddAs3Trait {
                            target_class: Box::new(class_anchor.clone()),
                            member_source: member_src,
                            parameterized_source: param_src,
                        },
                    });
                }
            }
        }

        // 2. Modified Slot/Const traits
        for (mkey, mtr) in &mod_members {
            if mkey.kind != As3TraitKeyKind::SlotOrConst {
                continue;
            }
            let Some(btr) = base_members.get(mkey) else {
                continue;
            };
            let b_const = extract_trait_const_value(base_abc, btr);
            let m_const = extract_trait_const_value(mod_abc, mtr);
            let b_type = format_multiname_qname(base_abc, trait_type_mn(btr));
            let m_type = format_multiname_qname(mod_abc, trait_type_mn(mtr));

            if b_type == m_type && b_const != m_const {
                if let (Some(old_val), Some(new_val)) = (b_const, m_const) {
                    let slot_anchor = build_as3_slot_anchor(
                        base_ws,
                        base_movie,
                        base_abc,
                        base_ci,
                        qname,
                        &mkey.name,
                        mkey.is_static,
                        btr,
                    );
                    let (exp_param, new_param) = match_const_params(&old_val, &new_val, params);
                    steps.push(RecipeStep {
                        step_id: alloc_step_id(),
                        description: format!(
                            "Patch default constant on `{qname}#{}`",
                            mkey.name
                        ),
                        target_anchor: Some(SemanticTargetAnchor::Code(Box::new(
                            slot_anchor.clone(),
                        ))),
                        op: RecipeStepOp::PatchConstant {
                            target_code: Box::new(slot_anchor),
                            expected: old_val,
                            new_value: new_val,
                            occurrence: None,
                            expected_param: exp_param,
                            new_value_param: new_param,
                        },
                    });
                }
            }
        }

        // 3. Constructor (`iinit`), `cinit`, and existing Method / Getter / Setter traits
        let mut method_pairs: Vec<(CodeMemberKind, String, bool, u32, u32, Option<String>)> =
            Vec::new();
        method_pairs.push((
            CodeMemberKind::As3Constructor,
            "constructor".to_owned(),
            false,
            base_abc.instances[base_ci].iinit,
            mod_abc.instances[mod_ci].iinit,
            None,
        ));
        method_pairs.push((
            CodeMemberKind::As3ClassInit,
            "cinit".to_owned(),
            true,
            base_abc.classes[base_ci].cinit,
            mod_abc.classes[mod_ci].cinit,
            None,
        ));
        for (mkey, mtr) in &mod_members {
            let Some(btr) = base_members.get(mkey) else {
                continue;
            };
            let (Some(b_midx), Some(m_midx)) = (trait_method_idx(btr), trait_method_idx(mtr))
            else {
                continue;
            };
            let cm_kind = match mkey.kind {
                As3TraitKeyKind::Method => CodeMemberKind::As3Method,
                As3TraitKeyKind::Getter => CodeMemberKind::As3Getter,
                As3TraitKeyKind::Setter => CodeMemberKind::As3Setter,
                As3TraitKeyKind::SlotOrConst => continue,
            };
            let bridge_name = wrap_bridges.get(mkey).map(|(bn, _)| bn.clone());
            method_pairs.push((
                cm_kind,
                mkey.name.clone(),
                mkey.is_static,
                b_midx,
                m_midx,
                bridge_name,
            ));
        }

        for (cm_kind, mname, is_static, b_midx, m_midx, bridge_opt) in method_pairs {
            if canonical_as3_method_fingerprint(base_abc, b_midx)
                == canonical_as3_method_fingerprint(mod_abc, m_midx)
            {
                continue;
            }
            let method_anchor = build_as3_method_anchor(
                base_ws,
                base_movie,
                base_abc,
                base_ci,
                qname,
                &mname,
                cm_kind,
                is_static,
                b_midx,
            );

            // Check if this method was wrapped via `WrapMethod`!
            if let Some(bridge_name) = bridge_opt {
                let (mut m_decl, _) = lift_method(mod_abc, m_midx)?;
                scrub_as3_method_pool_anchors(&mut m_decl);
                let mut body_stmts = m_decl.body.unwrap_or_default();
                rewrite_bridge_calls_to_orig_alias(&mut body_stmts, &bridge_name, "__orig");
                let mut body_src = String::new();
                for s in &body_stmts {
                    body_src.push_str(&afdec_avm2::printer::print_stmt(s));
                    body_src.push('\n');
                }
                let wrapper_body = replace_identifier_token(&body_src, &bridge_name, "__orig");
                let param_body = build_parameterized_source(None, &wrapper_body, params);
                steps.push(RecipeStep {
                    step_id: alloc_step_id(),
                    description: format!("Wrap AS3 method `{qname}#{mname}`"),
                    target_anchor: Some(SemanticTargetAnchor::Code(Box::new(
                        method_anchor.clone(),
                    ))),
                    op: RecipeStepOp::WrapAs3Method {
                        target_method: Box::new(method_anchor),
                        mode: MethodWrapMode::Around {
                            orig_alias: Some("__orig".to_owned()),
                            wrapper_body,
                        },
                        parameterized_body: param_body,
                    },
                });
                continue;
            }

            // Check if `b_midx` -> `m_midx` is a pure constant-value replacement!
            if let Some(const_replacements) =
                try_extract_avm2_pure_const_replacements(base_abc, b_midx, mod_abc, m_midx)
            {
                for (old_val, new_val) in const_replacements {
                    let (exp_param, new_param) = match_const_params(&old_val, &new_val, params);
                    steps.push(RecipeStep {
                        step_id: alloc_step_id(),
                        description: format!(
                            "Patch constant in AS3 method `{qname}#{mname}`"
                        ),
                        target_anchor: Some(SemanticTargetAnchor::Code(Box::new(
                            method_anchor.clone(),
                        ))),
                        op: RecipeStepOp::PatchConstant {
                            target_code: Box::new(method_anchor.clone()),
                            expected: old_val,
                            new_value: new_val,
                            occurrence: None,
                            expected_param: exp_param,
                            new_value_param: new_param,
                        },
                    });
                }
                continue;
            }

            // Full surgical single-method recompilation
            let (mut b_decl, _) = lift_method(base_abc, b_midx)?;
            scrub_as3_method_pool_anchors(&mut b_decl);
            let b_src = print_method_decl(&b_decl);

            let (mut m_decl, _) = lift_method(mod_abc, m_midx)?;
            scrub_as3_method_pool_anchors(&mut m_decl);
            let m_src = print_method_decl(&m_decl);
            let param_src = build_parameterized_source(Some(&b_src), &m_src, params);

            steps.push(RecipeStep {
                step_id: alloc_step_id(),
                description: format!("Update AS3 method `{qname}#{mname}`"),
                target_anchor: Some(SemanticTargetAnchor::Code(Box::new(method_anchor.clone()))),
                op: RecipeStepOp::WriteAs3Method {
                    target_method: Box::new(method_anchor),
                    source: m_src,
                    parameterized_source: param_src,
                },
            });
        }

        // 4. Removed traits
        for (bkey, _) in &base_members {
            if mod_members.contains_key(bkey) {
                continue;
            }
            let member_selector = match bkey.kind {
                As3TraitKeyKind::Getter => format!("get:{}", bkey.name),
                As3TraitKeyKind::Setter => format!("set:{}", bkey.name),
                _ => bkey.name.clone(),
            };
            steps.push(RecipeStep {
                step_id: alloc_step_id(),
                description: format!("Remove trait `{member_selector}` from `{qname}`"),
                target_anchor: Some(SemanticTargetAnchor::Code(Box::new(class_anchor.clone()))),
                op: RecipeStepOp::RemoveAs3Trait {
                    target_class: Box::new(class_anchor.clone()),
                    member_name: member_selector,
                    is_static: Some(bkey.is_static),
                },
            });
        }
    }

    Ok(())
}

// ============================================================================
// AS2 Diffing & Anchor Construction
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn extract_as2_movie_steps(
    base_ws: &WorkspaceGraph,
    base_movie: &MovieSnapshot,
    mod_movie: &MovieSnapshot,
    movie_anchor: &MovieTargetAnchor,
    params: &BTreeMap<String, RecipeParamValue>,
    sym_builder: &mut SymbolAnchorBuilder<'_>,
    alloc_step_id: &mut impl FnMut() -> String,
    steps: &mut Vec<RecipeStep>,
) -> Result<(), AuthorError> {
    for mod_unit in &mod_movie.as2_units {
        let Some(&base_uid) = base_movie.as2_target_to_unit.get(&mod_unit.target) else {
            // Newly created AS2 unit!
            let cl = &mod_movie.avm1_clusters[mod_unit.cluster_idx];
            let ent = &cl.entries[mod_unit.entry_idx];
            let decomp = decompile_cluster_entry(cl, ent);
            let (as2_kind, owner_cid_opt, frame, idx, _, _) =
                decompose_as2_target(&mod_unit.target);
            let owner_symbol = match owner_cid_opt {
                Some(cid) => Some(sym_builder.resolve_modified_symbol_ref(
                    base_movie.movie_id,
                    mod_movie.movie_id,
                    cid,
                )?),
                None => None,
            };
            let param_src = build_parameterized_source(None, &decomp.source, params);
            steps.push(RecipeStep {
                step_id: alloc_step_id(),
                description: format!("Create AS2 script unit `{}`", mod_unit.uri),
                target_anchor: None,
                op: RecipeStepOp::CreateAs2Unit {
                    movie_anchor: movie_anchor.clone(),
                    as2_kind,
                    owner_symbol,
                    frame,
                    action_or_cond_index: idx,
                    source: decomp.source,
                    parameterized_source: param_src,
                },
            });
            continue;
        };

        let base_fp = canonical_as2_unit_fingerprint(base_movie, base_uid);
        let mod_fp = canonical_as2_unit_fingerprint(mod_movie, mod_unit.unit_id);
        if base_fp == mod_fp {
            continue;
        }

        let unit_anchor =
            build_as2_unit_anchor(base_ws, base_movie, base_uid, sym_builder)?;
        let base_unit_entry = &base_movie.as2_units[base_uid.0 as usize];
        let b_cl = &base_movie.avm1_clusters[base_unit_entry.cluster_idx];
        let b_ent = &b_cl.entries[base_unit_entry.entry_idx];
        let m_cl = &mod_movie.avm1_clusters[mod_unit.cluster_idx];
        let m_ent = &m_cl.entries[mod_unit.entry_idx];

        let b_src = decompile_cluster_entry(b_cl, b_ent).source;
        let m_src = decompile_cluster_entry(m_cl, m_ent).source;
        let param_src = build_parameterized_source(Some(&b_src), &m_src, params);

        steps.push(RecipeStep {
            step_id: alloc_step_id(),
            description: format!("Update AS2 script unit `{}`", base_unit_entry.uri),
            target_anchor: Some(SemanticTargetAnchor::Code(Box::new(unit_anchor.clone()))),
            op: RecipeStepOp::WriteAs2Unit {
                target_unit: Box::new(unit_anchor),
                source: m_src,
                parameterized_source: param_src,
            },
        });
    }
    Ok(())
}

// ============================================================================
// Multi-Signal Scoring & Disambiguation Implementation
// ============================================================================

fn relocate_movie_anchor(
    anchor: &MovieTargetAnchor,
    target_ws: &WorkspaceGraph,
    opts: &RecipeApplyOptions,
) -> Result<MovieId, AuthorError> {
    if let Ok(mid) = target_ws.movie_id_by_alias(&anchor.preferred_alias) {
        return Ok(mid);
    }
    if target_ws.movie_order.len() == 1 {
        let only_mid = target_ws.movie_order[0];
        let m = &target_ws.movies[&only_mid];
        if vm_compatible(anchor.vm, m.vm) {
            return Ok(only_mid);
        }
    }

    let mut scored: Vec<(f64, MovieId, String)> = Vec::new();
    for &mid in &target_ws.movie_order {
        let m = &target_ws.movies[&mid];
        if !vm_compatible(anchor.vm, m.vm) {
            continue;
        }
        let cand_anchor = build_movie_target_anchor(m);
        let mut score = 0.0;
        let mut weight = 0.0;
        if let (Some(ref a_stem), Some(ref c_stem)) =
            (&anchor.rel_path_stem, &cand_anchor.rel_path_stem)
        {
            weight += 0.35;
            if a_stem.eq_ignore_ascii_case(c_stem) {
                score += 0.35;
            }
        }
        if anchor.document_class.is_some() {
            weight += 0.30;
            if anchor.document_class == cand_anchor.document_class {
                score += 0.30;
            }
        }
        if !anchor.signature_names.is_empty() {
            weight += 0.35;
            score += 0.35 * jaccard_slice(&anchor.signature_names, &cand_anchor.signature_names);
        }
        let norm = if weight > 0.0 { score / weight } else { 0.5 };
        scored.push((norm, mid, m.alias.clone()));
    }
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.2.cmp(&b.2)));

    let Some((best_score, best_mid, best_alias)) = scored.first().cloned() else {
        return Err(AuthorError::InvalidSpec(format!(
            "movie relocation failed for `{}`: no mounted movie with compatible VM `{:?}`",
            anchor.preferred_alias, anchor.vm
        )));
    };
    if best_score < opts.min_confidence {
        return Err(AuthorError::InvalidSpec(format!(
            "movie relocation failed for `{}`: best candidate `{best_alias}` scored {best_score:.3} (< min_confidence {:.3})",
            anchor.preferred_alias, opts.min_confidence
        )));
    }
    if let Some((second_score, _, second_alias)) = scored.get(1) {
        if best_score - *second_score < opts.min_disambiguation_margin {
            return Err(AuthorError::InvalidSpec(format!(
                "ambiguous movie relocation for `{}`: candidates `{best_alias}` ({best_score:.3}) and `{second_alias}` ({second_score:.3}) within margin {:.3}",
                anchor.preferred_alias, opts.min_disambiguation_margin
            )));
        }
    }
    Ok(best_mid)
}

fn vm_compatible(want: afdec_graph::VmKind, have: afdec_graph::VmKind) -> bool {
    want == have
        || have == afdec_graph::VmKind::Hybrid
        || want == afdec_graph::VmKind::Hybrid
}

fn relocate_single_symbol_anchor(
    logical_id: &str,
    anchor: &SymbolTargetAnchor,
    target_ws: &WorkspaceGraph,
    target_movie: &MovieSnapshot,
    opts: &RecipeApplyOptions,
) -> Result<RelocatedSymbolBinding, AuthorError> {
    if anchor.kind == SymbolKind::Stage {
        return Ok(RelocatedSymbolBinding {
            logical_id: logical_id.to_owned(),
            resolved_uri: SymbolUri::stage(&target_movie.alias),
            movie_alias: target_movie.alias.clone(),
            character_id: CharacterId::STAGE,
            confidence: 1.0,
            runner_up_confidence: None,
            matched_signals: vec!["root_stage".to_owned()],
        });
    }

    let mut cids: Vec<CharacterId> = target_movie
        .symbols
        .iter()
        .filter_map(|(&cid, e)| (e.kind == anchor.kind).then_some(cid))
        .collect();
    cids.sort_unstable();

    if cids.is_empty() {
        return Err(AuthorError::InvalidSpec(format!(
            "relocation failed for symbol `{logical_id}` (kind `{:?}`): no symbols of kind `{:?}` exist in movie `{}`",
            anchor.kind, anchor.kind, target_movie.alias
        )));
    }

    struct ScoredSym {
        cid: CharacterId,
        score: f64,
        matched: Vec<String>,
        missing: Vec<String>,
    }

    let mut candidates: Vec<ScoredSym> = Vec::with_capacity(cids.len());
    for cid in cids {
        let cand = build_symbol_target_anchor(target_ws, target_movie, cid)?;
        let (score, matched, missing) = score_symbol_anchor(anchor, &cand);
        candidates.push(ScoredSym {
            cid,
            score,
            matched,
            missing,
        });
    }

    candidates.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.cid.cmp(&b.cid)));
    let best = &candidates[0];
    let runner_up = candidates.get(1);

    if best.score < opts.min_confidence {
        return Err(AuthorError::InvalidSpec(format!(
            "relocation failed for symbol `{logical_id}` (kind `{:?}` in `{}`): best candidate `swf://{}/symbol/{}` scored {:.3} (< safety threshold {:.3}); missing/mismatched anchors: [{}]",
            anchor.kind,
            target_movie.alias,
            target_movie.alias,
            best.cid.0,
            best.score,
            opts.min_confidence,
            best.missing.join(", ")
        )));
    }

    if let Some(second) = runner_up {
        if best.score - second.score < opts.min_disambiguation_margin {
            let tied: Vec<String> = candidates
                .iter()
                .take_while(|c| best.score - c.score < opts.min_disambiguation_margin)
                .map(|c| {
                    format!(
                        "swf://{}/symbol/{} (score={:.3})",
                        target_movie.alias, c.cid.0, c.score
                    )
                })
                .collect();
            return Err(AuthorError::InvalidSpec(format!(
                "ambiguous symbol relocation for `{logical_id}` (kind `{:?}` in `{}`): multiple candidates within disambiguation margin {:.3}: [{}]; missing disambiguating anchors: [{}]",
                anchor.kind,
                target_movie.alias,
                opts.min_disambiguation_margin,
                tied.join(", "),
                if best.missing.is_empty() {
                    "identical unexported geometry/topology".to_owned()
                } else {
                    best.missing.join(", ")
                }
            )));
        }
    }

    Ok(RelocatedSymbolBinding {
        logical_id: logical_id.to_owned(),
        resolved_uri: SymbolUri::from_id(&target_movie.alias, best.cid),
        movie_alias: target_movie.alias.clone(),
        character_id: best.cid,
        confidence: best.score,
        runner_up_confidence: runner_up.map(|r| r.score),
        matched_signals: best.matched.clone(),
    })
}

fn score_symbol_anchor(
    anchor: &SymbolTargetAnchor,
    cand: &SymbolTargetAnchor,
) -> (f64, Vec<String>, Vec<String>) {
    let mut earned = 0.0;
    let mut total_w = 0.0;
    let mut matched = Vec::new();
    let mut missing = Vec::new();

    // 1. Linkage / Class Binding / Import Binding (high-weight primary identity signal)
    let has_linkage_anchor = anchor.as3_class.is_some()
        || !anchor.export_names.is_empty()
        || anchor.import_binding.is_some();
    if has_linkage_anchor {
        let w = 0.40;
        total_w += w;
        let mut sub_score = 0.0;
        let mut sub_parts = 0usize;
        if let Some(ref a_cls) = anchor.as3_class {
            sub_parts += 1;
            if cand.as3_class.as_deref() == Some(a_cls.as_str()) {
                sub_score += 1.0;
                matched.push(format!("as3_class:{a_cls}"));
            } else {
                missing.push(format!("as3_class:{a_cls}"));
            }
        }
        if !anchor.export_names.is_empty() {
            sub_parts += 1;
            let ov = jaccard_slice(&anchor.export_names, &cand.export_names);
            if ov > 0.0 {
                sub_score += ov;
                matched.push(format!("export_names({ov:.2})"));
            } else {
                missing.push(format!("export_names:{:?}", anchor.export_names));
            }
        }
        if let Some(ref a_imp) = anchor.import_binding {
            sub_parts += 1;
            if cand.import_binding.as_ref().is_some_and(|c| c.1 == a_imp.1) {
                sub_score += 1.0;
                matched.push(format!("import_binding:{}", a_imp.1));
            } else {
                missing.push(format!("import_binding:{}", a_imp.1));
            }
        }
        earned += w * (sub_score / sub_parts.max(1) as f64);
    } else if cand.as3_class.is_some() || !cand.export_names.is_empty() {
        // Anchor was anonymous, whereas candidate has an explicit linkage binding -> slight mismatch penalty
        total_w += 0.12;
        missing.push("expected_anonymous_symbol".to_owned());
    }

    // 2. Dynamic Text variable / Static text preview (for EditText / StaticText)
    if anchor.text_variable_name.is_some() || anchor.text_preview.is_some() {
        let w = 0.30;
        total_w += w;
        let var_ok = match (&anchor.text_variable_name, &cand.text_variable_name) {
            (Some(a), Some(c)) if a == c => {
                matched.push(format!("text_var:{a}"));
                true
            }
            (Some(a), _) => {
                missing.push(format!("text_var:{a}"));
                false
            }
            (None, _) => true,
        };
        let txt_ok = match (&anchor.text_preview, &cand.text_preview) {
            (Some(a), Some(c)) if a == c => {
                matched.push("text_preview".to_owned());
                true
            }
            (Some(_), _) => {
                missing.push("text_preview".to_owned());
                false
            }
            (None, _) => true,
        };
        if var_ok && txt_ok {
            earned += w;
        } else if var_ok || txt_ok {
            earned += w * 0.5;
        }
    }

    // 3. Display Tree Parent-Child Topology (`child_kind_multiset`, `child_instance_names`, `parent_hints`, `parent_depths`)
    if !anchor.child_kind_multiset.is_empty()
        || !anchor.child_instance_names.is_empty()
        || !anchor.parent_hints.is_empty()
    {
        if !anchor.child_kind_multiset.is_empty() {
            let w = 0.18;
            total_w += w;
            let sim = multiset_similarity(&anchor.child_kind_multiset, &cand.child_kind_multiset);
            earned += w * sim;
            if sim >= 0.7 {
                matched.push(format!("child_multiset({sim:.2})"));
            } else {
                missing.push("child_kind_multiset".to_owned());
            }
        }
        if !anchor.child_instance_names.is_empty() {
            let w = 0.15;
            total_w += w;
            let sim = jaccard_slice(&anchor.child_instance_names, &cand.child_instance_names);
            earned += w * sim;
            if sim >= 0.5 {
                matched.push(format!("child_instance_names({sim:.2})"));
            } else {
                missing.push("child_instance_names".to_owned());
            }
        }
        if !anchor.parent_hints.is_empty() {
            let w = 0.16;
            total_w += w;
            let sim = jaccard_slice(&anchor.parent_hints, &cand.parent_hints);
            earned += w * sim;
            if sim > 0.0 {
                matched.push(format!("parent_hints({sim:.2})"));
            } else {
                missing.push(format!("parent_hints:{:?}", anchor.parent_hints));
            }
        }
        if !anchor.parent_depths.is_empty() {
            let w = 0.08;
            total_w += w;
            let sim = jaccard_slice(&anchor.parent_depths, &cand.parent_depths);
            earned += w * sim;
            if sim > 0.0 {
                matched.push("parent_depths".to_owned());
            }
        }
    }

    // 4. Timeline Frame Count & Frame Labels
    if let Some(a_fc) = anchor.frame_count {
        let w = 0.08;
        total_w += w;
        if cand.frame_count == Some(a_fc) {
            earned += w;
            matched.push(format!("frame_count:{a_fc}"));
        } else {
            missing.push(format!("frame_count:{a_fc}"));
        }
    }
    if !anchor.frame_labels.is_empty() {
        let w = 0.12;
        total_w += w;
        let sim = jaccard_slice(&anchor.frame_labels, &cand.frame_labels);
        earned += w * sim;
        if sim > 0.0 {
            matched.push("frame_labels".to_owned());
        } else {
            missing.push("frame_labels".to_owned());
        }
    }

    // 5. Bounding Box, 9-Slice ScalingGrid, and CharacterId-Free Geometry/Content Fingerprint
    if let Some(a_bounds) = anchor.bounds_px {
        let w = 0.14;
        total_w += w;
        if let Some(c_bounds) = cand.bounds_px {
            let sim = rect_px_similarity(a_bounds, c_bounds);
            earned += w * sim;
            if sim >= 0.85 {
                matched.push(format!("bounds_px({:.0}x{:.0})", a_bounds.w, a_bounds.h));
            } else {
                missing.push(format!("bounds_px({:.0}x{:.0})", a_bounds.w, a_bounds.h));
            }
        } else {
            missing.push("bounds_px".to_owned());
        }
    }
    if let Some(a_grid) = anchor.scaling_grid_px {
        let w = 0.14;
        total_w += w;
        if let Some(c_grid) = cand.scaling_grid_px {
            let sim = rect_px_similarity(a_grid, c_grid);
            earned += w * sim;
            if sim >= 0.85 {
                matched.push("scaling_grid_px".to_owned());
            } else {
                missing.push("scaling_grid_px".to_owned());
            }
        } else {
            missing.push("scaling_grid_px".to_owned());
        }
    }
    if let Some(ref a_geom) = anchor.geometry_signature {
        let w = 0.22;
        total_w += w;
        if let Some(ref c_geom) = cand.geometry_signature {
            if a_geom.char_id_free_content_hash == c_geom.char_id_free_content_hash {
                earned += w;
                matched.push("char_id_free_content_hash".to_owned());
            } else {
                let mut partial: f64 = 0.0;
                if a_geom.layer_count == c_geom.layer_count && a_geom.layer_count > 0 {
                    partial += 0.35;
                }
                if a_geom.primitive_count == c_geom.primitive_count && a_geom.primitive_count > 0 {
                    partial += 0.35;
                }
                if a_geom.fill_kinds == c_geom.fill_kinds && !a_geom.fill_kinds.is_empty() {
                    partial += 0.30;
                }
                if a_geom.bitmap_dimensions.is_some()
                    && a_geom.bitmap_dimensions == c_geom.bitmap_dimensions
                {
                    partial = partial.max(0.5);
                }
                earned += w * partial;
                if partial >= 0.6 {
                    matched.push("geometry_contour_shape".to_owned());
                } else {
                    missing.push("geometry_signature".to_owned());
                }
            }
        } else {
            missing.push("geometry_signature".to_owned());
        }
    }

    if total_w <= 1e-9 {
        return (0.5, vec!["kind_only".to_owned()], vec!["no_distinguishing_anchors".to_owned()]);
    }
    ((earned / total_w).clamp(0.0, 1.0), matched, missing)
}

fn relocate_single_step(
    step: &RecipeStep,
    target_ws: &WorkspaceGraph,
    symbol_bindings: &BTreeMap<LogicalSymbolId, RelocatedSymbolBinding>,
    created_symbol_movies: &FxHashMap<LogicalSymbolId, String>,
    effective_params: &BTreeMap<String, RecipeParamValue>,
    opts: &RecipeApplyOptions,
) -> Result<RelocatedStepTarget, AuthorError> {
    match &step.op {
        RecipeStepOp::CreateBitmapAsset { movie_anchor, .. }
        | RecipeStepOp::CreateBinaryAsset { movie_anchor, .. }
        | RecipeStepOp::CreateVisualVg { movie_anchor, .. }
        | RecipeStepOp::CreateSprite { movie_anchor, .. }
        | RecipeStepOp::CompileNewAs3Class { movie_anchor, .. }
        | RecipeStepOp::CreateAs2Unit { movie_anchor, .. } => {
            let mid = relocate_movie_anchor(movie_anchor, target_ws, opts)?;
            let alias = target_ws.movies[&mid].alias.clone();
            Ok(RelocatedStepTarget {
                step_id: step.step_id.clone(),
                target_movie: alias,
                resolved_uri: None,
                confidence: 1.0,
                runner_up_confidence: None,
                matched_signals: vec!["movie_anchor".to_owned()],
            })
        }
        RecipeStepOp::ReplaceBitmapAsset { target_symbol, .. }
        | RecipeStepOp::ReplaceBinaryAsset { target_symbol, .. }
        | RecipeStepOp::WriteVisualVg { target_symbol, .. }
        | RecipeStepOp::ConfigureSymbol { target_symbol, .. }
        | RecipeStepOp::MutateTimeline { target_symbol, .. }
        | RecipeStepOp::DeleteSymbol { target_symbol } => {
            if let Some(sym) = symbol_bindings.get(target_symbol) {
                Ok(RelocatedStepTarget {
                    step_id: step.step_id.clone(),
                    target_movie: sym.movie_alias.clone(),
                    resolved_uri: Some(sym.resolved_uri.clone().into()),
                    confidence: sym.confidence,
                    runner_up_confidence: sym.runner_up_confidence,
                    matched_signals: sym.matched_signals.clone(),
                })
            } else {
                // Newly created symbol from an earlier step in this same recipe!
                let creator_movie = find_created_symbol_movie(
                    step,
                    target_symbol,
                    created_symbol_movies,
                    target_ws,
                )?;
                Ok(RelocatedStepTarget {
                    step_id: step.step_id.clone(),
                    target_movie: creator_movie,
                    resolved_uri: None,
                    confidence: 1.0,
                    runner_up_confidence: None,
                    matched_signals: vec![format!("intra_recipe_symbol:{target_symbol}")],
                })
            }
        }
        RecipeStepOp::AddAs3Trait { target_class, .. }
        | RecipeStepOp::RemoveAs3Trait { target_class, .. }
        | RecipeStepOp::WriteAs3Class { target_class, .. } => {
            relocate_code_target_anchor(
                &step.step_id,
                target_class,
                target_ws,
                symbol_bindings,
                effective_params,
                opts,
            )
        }
        RecipeStepOp::WrapAs3Method { target_method, .. }
        | RecipeStepOp::WriteAs3Method { target_method, .. } => {
            relocate_code_target_anchor(
                &step.step_id,
                target_method,
                target_ws,
                symbol_bindings,
                effective_params,
                opts,
            )
        }
        RecipeStepOp::PatchConstant { target_code, .. } => relocate_code_target_anchor(
            &step.step_id,
            target_code,
            target_ws,
            symbol_bindings,
            effective_params,
            opts,
        ),
        RecipeStepOp::WriteAs2Unit { target_unit, .. } => relocate_code_target_anchor(
            &step.step_id,
            target_unit,
            target_ws,
            symbol_bindings,
            effective_params,
            opts,
        ),
    }
}

fn find_created_symbol_movie(
    step: &RecipeStep,
    target_symbol: &str,
    created_symbol_movies: &FxHashMap<LogicalSymbolId, String>,
    target_ws: &WorkspaceGraph,
) -> Result<String, AuthorError> {
    if let Some(alias) = created_symbol_movies.get(target_symbol) {
        return Ok(alias.clone());
    }
    target_ws
        .movie_order
        .first()
        .and_then(|m| target_ws.movies.get(m))
        .map(|mv| mv.alias.clone())
        .ok_or_else(|| {
            AuthorError::InvalidSpec(format!(
                "cannot resolve movie for intra-recipe symbol `{target_symbol}` in step `{}`",
                step.step_id
            ))
        })
}

fn relocate_code_target_anchor(
    step_id: &str,
    anchor: &CodeTargetAnchor,
    target_ws: &WorkspaceGraph,
    symbol_bindings: &BTreeMap<LogicalSymbolId, RelocatedSymbolBinding>,
    effective_params: &BTreeMap<String, RecipeParamValue>,
    opts: &RecipeApplyOptions,
) -> Result<RelocatedStepTarget, AuthorError> {
    let target_mid = relocate_movie_anchor(&anchor.movie_anchor, target_ws, opts)?;
    let target_movie = &target_ws.movies[&target_mid];

    struct ScoredCode {
        uri: AfdecUri,
        score: f64,
        matched: Vec<String>,
        missing: Vec<String>,
    }

    let mut candidates: Vec<ScoredCode> = Vec::new();

    match anchor.member_kind {
        CodeMemberKind::As3Class => {
            for abc in &target_movie.abcs {
                for cl in afdec_avm2::list_classes(abc) {
                    let cand = build_as3_class_anchor(
                        target_ws,
                        target_movie,
                        abc,
                        cl.class_idx,
                        &cl.qname,
                    );
                    let (score, matched, missing) =
                        score_code_anchor(anchor, &cand, symbol_bindings, effective_params);
                    candidates.push(ScoredCode {
                        uri: AfdecUri::as3(&target_movie.alias, &cl.qname, None),
                        score,
                        matched,
                        missing,
                    });
                }
            }
        }
        CodeMemberKind::As3Slot | CodeMemberKind::As3Const => {
            for abc in &target_movie.abcs {
                for cl in afdec_avm2::list_classes(abc) {
                    let inst = &abc.instances[cl.class_idx];
                    let cls = &abc.classes[cl.class_idx];
                    for (is_static, traits) in [(false, &inst.traits), (true, &cls.traits)] {
                        for tr in traits {
                            let is_const = matches!(tr.data, TraitData::Const { .. });
                            let is_slot = matches!(tr.data, TraitData::Slot { .. });
                            if !is_const && !is_slot {
                                continue;
                            }
                            let (_, lname, _) = extract_qname_parts(abc, tr.name);
                            let cand = build_as3_slot_anchor(
                                target_ws,
                                target_movie,
                                abc,
                                cl.class_idx,
                                &cl.qname,
                                lname.as_str(),
                                is_static,
                                tr,
                            );
                            let (score, matched, missing) = score_code_anchor(
                                anchor,
                                &cand,
                                symbol_bindings,
                                effective_params,
                            );
                            candidates.push(ScoredCode {
                                uri: AfdecUri::as3(
                                    &target_movie.alias,
                                    &cl.qname,
                                    Some(lname.as_str().to_owned()),
                                ),
                                score,
                                matched,
                                missing,
                            });
                        }
                    }
                }
            }
        }
        CodeMemberKind::As3Constructor
        | CodeMemberKind::As3ClassInit
        | CodeMemberKind::As3Method
        | CodeMemberKind::As3Getter
        | CodeMemberKind::As3Setter => {
            // Prioritize scanning the matching class first + other classes for cross-class/renamed safety
            for abc in &target_movie.abcs {
                for cl in afdec_avm2::list_classes(abc) {
                    // Optimization: if exact `class_qname` exists in `target_movie`, skip unrelated classes
                    // unless their short name or canonical hash could plausibly match.
                    let inst = &abc.instances[cl.class_idx];
                    let cls = &abc.classes[cl.class_idx];
                    if anchor.member_kind == CodeMemberKind::As3Constructor {
                        let cand = build_as3_method_anchor(
                            target_ws,
                            target_movie,
                            abc,
                            cl.class_idx,
                            &cl.qname,
                            "constructor",
                            CodeMemberKind::As3Constructor,
                            false,
                            inst.iinit,
                        );
                        let (score, matched, missing) =
                            score_code_anchor(anchor, &cand, symbol_bindings, effective_params);
                        candidates.push(ScoredCode {
                            uri: AfdecUri::as3(
                                &target_movie.alias,
                                &cl.qname,
                                Some("constructor".to_owned()),
                            ),
                            score,
                            matched,
                            missing,
                        });
                    } else if anchor.member_kind == CodeMemberKind::As3ClassInit {
                        let cand = build_as3_method_anchor(
                            target_ws,
                            target_movie,
                            abc,
                            cl.class_idx,
                            &cl.qname,
                            "cinit",
                            CodeMemberKind::As3ClassInit,
                            true,
                            cls.cinit,
                        );
                        let (score, matched, missing) =
                            score_code_anchor(anchor, &cand, symbol_bindings, effective_params);
                        candidates.push(ScoredCode {
                            uri: AfdecUri::as3(
                                &target_movie.alias,
                                &cl.qname,
                                Some("cinit".to_owned()),
                            ),
                            score,
                            matched,
                            missing,
                        });
                    } else {
                        for (is_static, traits) in [(false, &inst.traits), (true, &cls.traits)] {
                            for tr in traits {
                                let (cm_kind, midx, uri_prefix) = match tr.data {
                                    TraitData::Method { method, .. } => {
                                        (CodeMemberKind::As3Method, method, "")
                                    }
                                    TraitData::Function { function, .. } => {
                                        (CodeMemberKind::As3Method, function, "")
                                    }
                                    TraitData::Getter { method, .. } => {
                                        (CodeMemberKind::As3Getter, method, "get:")
                                    }
                                    TraitData::Setter { method, .. } => {
                                        (CodeMemberKind::As3Setter, method, "set:")
                                    }
                                    _ => continue,
                                };
                                if cm_kind != anchor.member_kind {
                                    continue;
                                }
                                let (_, lname, _) = extract_qname_parts(abc, tr.name);
                                let cand = build_as3_method_anchor(
                                    target_ws,
                                    target_movie,
                                    abc,
                                    cl.class_idx,
                                    &cl.qname,
                                    lname.as_str(),
                                    cm_kind,
                                    is_static,
                                    midx,
                                );
                                let (score, matched, missing) = score_code_anchor(
                                    anchor,
                                    &cand,
                                    symbol_bindings,
                                    effective_params,
                                );
                                candidates.push(ScoredCode {
                                    uri: AfdecUri::as3(
                                        &target_movie.alias,
                                        &cl.qname,
                                        Some(format!("{uri_prefix}{lname}")),
                                    ),
                                    score,
                                    matched,
                                    missing,
                                });
                            }
                        }
                    }
                }
            }
        }
        CodeMemberKind::As2Unit => {
            for unit in &target_movie.as2_units {
                let cand = build_as2_candidate_anchor(target_ws, target_movie, unit.unit_id);
                let (score, matched, missing) = score_as2_code_anchor(
                    anchor,
                    &cand,
                    &unit.target,
                    symbol_bindings,
                );
                candidates.push(ScoredCode {
                    uri: unit.uri.clone().into(),
                    score,
                    matched,
                    missing,
                });
            }
        }
    }

    if candidates.is_empty() {
        return Err(AuthorError::InvalidSpec(format!(
            "code relocation failed for step `{step_id}` (`{:?}` in `{}`): zero candidate code units found",
            anchor.member_kind, target_movie.alias
        )));
    }

    candidates.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.uri.cmp(&b.uri)));
    let best = &candidates[0];
    let runner_up = candidates.get(1);

    if best.score < opts.min_confidence {
        return Err(AuthorError::InvalidSpec(format!(
            "code relocation failed for step `{step_id}` (target `{:?}` `{:?}#{:?}`): best candidate `{}` scored {:.3} (< safety threshold {:.3}); missing/mismatched anchors: [{}]",
            anchor.member_kind,
            anchor.class_qname,
            anchor.member_name,
            best.uri,
            best.score,
            opts.min_confidence,
            best.missing.join(", ")
        )));
    }

    if let Some(second) = runner_up {
        if best.score - second.score < opts.min_disambiguation_margin {
            let tied: Vec<String> = candidates
                .iter()
                .take_while(|c| best.score - c.score < opts.min_disambiguation_margin)
                .map(|c| format!("{} (score={:.3})", c.uri, c.score))
                .collect();
            return Err(AuthorError::InvalidSpec(format!(
                "ambiguous code relocation for step `{step_id}`: multiple candidates within disambiguation margin {:.3}: [{}]; missing disambiguating anchors: [{}]",
                opts.min_disambiguation_margin,
                tied.join(", "),
                best.missing.join(", ")
            )));
        }
    }

    Ok(RelocatedStepTarget {
        step_id: step_id.to_owned(),
        target_movie: target_movie.alias.clone(),
        resolved_uri: Some(best.uri.clone()),
        confidence: best.score,
        runner_up_confidence: runner_up.map(|r| r.score),
        matched_signals: best.matched.clone(),
    })
}

fn score_code_anchor(
    anchor: &CodeTargetAnchor,
    cand: &CodeTargetAnchor,
    _symbol_bindings: &BTreeMap<LogicalSymbolId, RelocatedSymbolBinding>,
    effective_params: &BTreeMap<String, RecipeParamValue>,
) -> (f64, Vec<String>, Vec<String>) {
    if anchor.member_kind != cand.member_kind {
        return (0.0, Vec::new(), vec!["member_kind".to_owned()]);
    }

    let mut earned = 0.0;
    let mut total_w = 0.0;
    let mut matched = Vec::new();
    let mut missing = Vec::new();

    // 1. Class QName (`0.34` for As3Class, `0.28` for members)
    if let Some(ref a_cls) = anchor.class_qname {
        let w = if anchor.member_kind == CodeMemberKind::As3Class {
            0.34
        } else {
            0.28
        };
        total_w += w;
        if cand.class_qname.as_deref() == Some(a_cls.as_str()) {
            earned += w;
            matched.push(format!("class_qname:{a_cls}"));
        } else if cand
            .class_qname
            .as_deref()
            .and_then(|q| q.rsplit('.').next())
            == a_cls.rsplit('.').next()
        {
            earned += w * 0.45;
            matched.push("class_short_name".to_owned());
            missing.push(format!("package_of:{a_cls}"));
        } else {
            missing.push(format!("class_qname:{a_cls}"));
        }
    }

    // 2. Member Name & Static Flag (`0.26`) or Class Declared Members (`0.22`)
    if let Some(ref a_mem) = anchor.member_name {
        let w = 0.26;
        total_w += w;
        if cand.member_name.as_deref() == Some(a_mem.as_str()) && cand.is_static == anchor.is_static
        {
            earned += w;
            matched.push(format!("member:{a_mem}"));
        } else {
            missing.push(format!("member:{a_mem}"));
        }
    } else if anchor.member_kind == CodeMemberKind::As3Class
        && !anchor.declared_functions.is_empty()
    {
        let w = 0.22;
        total_w += w;
        let recall = containment_recall(&anchor.declared_functions, &cand.declared_functions);
        let jacc = jaccard_slice(&anchor.declared_functions, &cand.declared_functions);
        let sim = 0.7 * recall + 0.3 * jacc;
        earned += w * sim;
        if recall >= 0.6 {
            matched.push(format!("class_members(recall={recall:.2})"));
        } else {
            missing.push("class_declared_members".to_owned());
        }
    }

    // 3. Signature: Parameter Types, Return/Value Type, Arity (`0.16`)
    if anchor.return_or_value_type.is_some() || !anchor.param_types.is_empty() {
        let w = 0.16;
        total_w += w;
        let ret_ok = anchor.return_or_value_type == cand.return_or_value_type;
        let params_ok = anchor.param_types == cand.param_types && anchor.has_rest == cand.has_rest;
        if ret_ok && params_ok {
            earned += w;
            matched.push("type_signature".to_owned());
        } else if ret_ok || (anchor.param_types.len() == cand.param_types.len() && !anchor.param_types.is_empty()) {
            earned += w * 0.4;
            missing.push("exact_type_signature".to_owned());
        } else {
            missing.push("type_signature".to_owned());
        }
    }

    // 4. Canonical Semantic Hash (`0.14`)
    if !anchor.canonical_semantic_hash.is_empty() {
        let w = 0.14;
        total_w += w;
        if anchor.canonical_semantic_hash == cand.canonical_semantic_hash {
            earned += w;
            matched.push("canonical_semantic_hash".to_owned());
        } else {
            missing.push("canonical_semantic_hash".to_owned());
        }
    }

    // 5. Call & Property Access Neighborhood (`0.10`)
    let has_nb = !anchor.called_methods.is_empty()
        || !anchor.read_properties.is_empty()
        || !anchor.written_properties.is_empty();
    if has_nb {
        let w = 0.10;
        total_w += w;
        if anchor.neighborhood_fingerprint == cand.neighborhood_fingerprint {
            earned += w;
            matched.push("neighborhood_fingerprint".to_owned());
        } else {
            let mut parts = 0usize;
            let mut sum = 0.0;
            if !anchor.called_methods.is_empty() {
                parts += 1;
                sum += jaccard_slice(&anchor.called_methods, &cand.called_methods);
            }
            if !anchor.read_properties.is_empty() {
                parts += 1;
                sum += jaccard_slice(&anchor.read_properties, &cand.read_properties);
            }
            if !anchor.written_properties.is_empty() {
                parts += 1;
                sum += jaccard_slice(&anchor.written_properties, &cand.written_properties);
            }
            let sim = sum / parts.max(1) as f64;
            earned += w * sim;
            if sim >= 0.5 {
                matched.push(format!("neighborhood({sim:.2})"));
            } else {
                missing.push("call_property_neighborhood".to_owned());
            }
        }
    }

    // 6. Feature String & Numeric Literals (`0.06`, parameter-override aware)
    if !anchor.string_literals.is_empty() || !anchor.numeric_literals.is_empty() {
        let w = 0.06;
        total_w += w;
        let mut expected_nums = anchor.numeric_literals.clone();
        for (pk, pv) in effective_params {
            if pk.starts_with("old_") {
                if let Some(iv) = pv.as_i64() {
                    if !expected_nums.contains(&iv) {
                        expected_nums.push(iv);
                    }
                }
            }
        }
        expected_nums.sort_unstable();
        let mut parts = 0usize;
        let mut sum = 0.0;
        if !anchor.string_literals.is_empty() {
            parts += 1;
            sum += jaccard_slice(&anchor.string_literals, &cand.string_literals);
        }
        if !expected_nums.is_empty() {
            parts += 1;
            sum += jaccard_slice(&expected_nums, &cand.numeric_literals);
        }
        let sim = sum / parts.max(1) as f64;
        earned += w * sim;
        if sim >= 0.5 {
            matched.push("feature_literals".to_owned());
        } else {
            missing.push("feature_literals".to_owned());
        }
    }

    if total_w <= 1e-9 {
        return (0.0, matched, missing);
    }
    ((earned / total_w).clamp(0.0, 1.0), matched, missing)
}

fn score_as2_code_anchor(
    anchor: &CodeTargetAnchor,
    cand: &CodeTargetAnchor,
    cand_target: &As2Target,
    symbol_bindings: &BTreeMap<LogicalSymbolId, RelocatedSymbolBinding>,
) -> (f64, Vec<String>, Vec<String>) {
    if anchor.as2_kind != cand.as2_kind {
        return (0.0, Vec::new(), vec!["as2_unit_kind".to_owned()]);
    }
    let mut earned = 0.0;
    let mut total_w = 0.0;
    let mut matched = Vec::new();
    let mut missing = Vec::new();

    // 1. Relocated owner symbol (`CharacterId`-independent via `LogicalSymbolId`!)
    if let Some(ref sym_lid) = anchor.owner_symbol {
        let w = 0.35;
        total_w += w;
        let cand_owner = decompose_as2_target(cand_target).1;
        if let Some(bound) = symbol_bindings.get(sym_lid) {
            if cand_owner == Some(bound.character_id) {
                earned += w;
                matched.push(format!("owner_symbol:{sym_lid}"));
            } else {
                missing.push(format!("owner_symbol:{sym_lid}"));
            }
        }
    } else {
        total_w += 0.25;
        earned += 0.25;
        matched.push("root_owner".to_owned());
    }

    // 2. Frame / Depth / Event / Cond metadata
    if let Some(f) = anchor.frame {
        let w = 0.15;
        total_w += w;
        if cand.frame == Some(f) {
            earned += w;
            matched.push(format!("frame:{f}"));
        } else {
            missing.push(format!("frame:{f}"));
        }
    }
    if let Some(ref ev) = anchor.event_name {
        let w = 0.15;
        total_w += w;
        if cand.event_name.as_deref() == Some(ev.as_str()) {
            earned += w;
            matched.push(format!("event:{ev}"));
        } else {
            missing.push(format!("event:{ev}"));
        }
    }

    // 3. Canonical AS2 semantic hash + Neighborhood + Declared Functions + Literals
    if !anchor.canonical_semantic_hash.is_empty() {
        let w = 0.18;
        total_w += w;
        if anchor.canonical_semantic_hash == cand.canonical_semantic_hash {
            earned += w;
            matched.push("canonical_semantic_hash".to_owned());
        } else {
            missing.push("canonical_semantic_hash".to_owned());
        }
    }
    if !anchor.declared_functions.is_empty() {
        let w = 0.10;
        total_w += w;
        let sim = jaccard_slice(&anchor.declared_functions, &cand.declared_functions);
        earned += w * sim;
        if sim >= 0.5 {
            matched.push("declared_functions".to_owned());
        } else {
            missing.push("declared_functions".to_owned());
        }
    }
    let has_nb = !anchor.called_methods.is_empty()
        || !anchor.read_properties.is_empty()
        || !anchor.written_properties.is_empty();
    if has_nb {
        let w = 0.12;
        total_w += w;
        let sim = (jaccard_slice(&anchor.called_methods, &cand.called_methods)
            + jaccard_slice(&anchor.read_properties, &cand.read_properties)
            + jaccard_slice(&anchor.written_properties, &cand.written_properties))
            / 3.0;
        earned += w * sim;
        if sim >= 0.4 {
            matched.push("neighborhood".to_owned());
        } else {
            missing.push("neighborhood".to_owned());
        }
    }

    if total_w <= 1e-9 {
        return (0.5, matched, missing);
    }
    ((earned / total_w).clamp(0.0, 1.0), matched, missing)
}

// ============================================================================
// Step Execution Internals (CoW WorkspaceGraph Mutation)
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn execute_single_recipe_step(
    ws: &mut WorkspaceGraph,
    step: &RecipeStep,
    step_target: &RelocatedStepTarget,
    target_mid: MovieId,
    params: &BTreeMap<String, RecipeParamValue>,
    live_symbols: &mut FxHashMap<LogicalSymbolId, (MovieId, CharacterId)>,
    allocated_symbols: &mut BTreeMap<LogicalSymbolId, SymbolUri>,
) -> Result<(String, String), AuthorError> {
    match &step.op {
        RecipeStepOp::CreateBitmapAsset {
            logical_id,
            payload,
            ..
        } => {
            let (sym_uri, cid) = upsert_bitmap_in_movie(ws, target_mid, None, payload)?;
            live_symbols.insert(logical_id.clone(), (target_mid, cid));
            allocated_symbols.insert(logical_id.clone(), sym_uri.clone());
            Ok((
                sym_uri.to_string(),
                format!("allocated bitmap `{logical_id}` -> CharacterId({})", cid.0),
            ))
        }
        RecipeStepOp::ReplaceBitmapAsset {
            target_symbol,
            payload,
        } => {
            let &(_, cid) = live_symbols.get(target_symbol).ok_or_else(|| {
                AuthorError::InvalidSpec(format!("unknown symbol `{target_symbol}`"))
            })?;
            let (sym_uri, _) = upsert_bitmap_in_movie(ws, target_mid, Some(cid), payload)?;
            Ok((
                sym_uri.to_string(),
                format!("replaced bitmap `{target_symbol}` at CharacterId({})", cid.0),
            ))
        }
        RecipeStepOp::CreateBinaryAsset {
            logical_id,
            reserved,
            data_b64,
            ..
        } => {
            let raw = base64_decode(data_b64)?;
            let (sym_uri, cid) = upsert_binary_in_movie(ws, target_mid, None, *reserved, raw)?;
            live_symbols.insert(logical_id.clone(), (target_mid, cid));
            allocated_symbols.insert(logical_id.clone(), sym_uri.clone());
            Ok((
                sym_uri.to_string(),
                format!("allocated binary `{logical_id}` -> CharacterId({})", cid.0),
            ))
        }
        RecipeStepOp::ReplaceBinaryAsset {
            target_symbol,
            reserved,
            data_b64,
        } => {
            let &(_, cid) = live_symbols.get(target_symbol).ok_or_else(|| {
                AuthorError::InvalidSpec(format!("unknown symbol `{target_symbol}`"))
            })?;
            let raw = base64_decode(data_b64)?;
            let (sym_uri, _) =
                upsert_binary_in_movie(ws, target_mid, Some(cid), *reserved, raw)?;
            Ok((
                sym_uri.to_string(),
                format!("replaced binary `{target_symbol}` at CharacterId({})", cid.0),
            ))
        }
        RecipeStepOp::CreateVisualVg {
            logical_id,
            spec,
            vg_symbol_bindings,
            planar_weld,
            ..
        } => {
            let mat_spec =
                materialize_vg_spec(spec, vg_symbol_bindings, target_mid, live_symbols)?;
            let alias = ws.movies[&target_mid].alias.clone();
            let out = ws.write_vg(&alias, None, &mat_spec, *planar_weld)?;
            live_symbols.insert(logical_id.clone(), (target_mid, out.character_id));
            allocated_symbols.insert(logical_id.clone(), out.uri.clone());
            Ok((
                out.uri.to_string(),
                format!(
                    "created visual `{logical_id}` -> CharacterId({})",
                    out.character_id.0
                ),
            ))
        }
        RecipeStepOp::WriteVisualVg {
            target_symbol,
            spec,
            vg_symbol_bindings,
            planar_weld,
        } => {
            let &(smid, cid) = live_symbols.get(target_symbol).ok_or_else(|| {
                AuthorError::InvalidSpec(format!("unknown symbol `{target_symbol}`"))
            })?;
            let mat_spec = materialize_vg_spec(spec, vg_symbol_bindings, smid, live_symbols)?;
            let alias = ws.movies[&smid].alias.clone();
            let target_uri = SymbolUri::from_id(&alias, cid);
            let out = ws.write_vg(&alias, Some(&target_uri), &mat_spec, *planar_weld)?;
            Ok((
                out.uri.to_string(),
                format!("updated visual `{target_symbol}` at CharacterId({})", cid.0),
            ))
        }
        RecipeStepOp::CreateSprite {
            logical_id,
            frame_count,
            ..
        } => {
            let (sym_uri, cid) = create_sprite_in_movie(ws, target_mid, *frame_count)?;
            live_symbols.insert(logical_id.clone(), (target_mid, cid));
            allocated_symbols.insert(logical_id.clone(), sym_uri.clone());
            Ok((
                sym_uri.to_string(),
                format!(
                    "created DefineSprite `{logical_id}` -> CharacterId({})",
                    cid.0
                ),
            ))
        }
        RecipeStepOp::ConfigureSymbol {
            target_symbol,
            set_as3_class,
            set_export_names,
            set_scaling_grid_px,
        } => {
            let &(smid, cid) = live_symbols.get(target_symbol).ok_or_else(|| {
                AuthorError::InvalidSpec(format!("unknown symbol `{target_symbol}`"))
            })?;
            let sym_uri = configure_symbol_in_movie(
                ws,
                smid,
                cid,
                set_as3_class.as_ref(),
                set_export_names.as_ref(),
                set_scaling_grid_px.as_ref(),
            )?;
            Ok((
                sym_uri.to_string(),
                format!("configured bindings/scaling-grid on `{target_symbol}`"),
            ))
        }
        RecipeStepOp::MutateTimeline { target_symbol, ops } => {
            let &(smid, cid) = live_symbols.get(target_symbol).ok_or_else(|| {
                AuthorError::InvalidSpec(format!("unknown symbol `{target_symbol}`"))
            })?;
            let alias = ws.movies[&smid].alias.clone();
            let sym_uri = if cid.is_stage() {
                SymbolUri::stage(&alias)
            } else {
                SymbolUri::from_id(&alias, cid)
            };
            let updated_tl = apply_declarative_timeline_ops(ws, &sym_uri, smid, ops, live_symbols)?;
            Ok((
                sym_uri.to_string(),
                format!(
                    "mutated timeline `{target_symbol}` ({} frame(s), {} track(s))",
                    updated_tl.frame_count,
                    updated_tl.tracks.len()
                ),
            ))
        }
        RecipeStepOp::DeleteSymbol { target_symbol } => {
            let &(smid, cid) = live_symbols.get(target_symbol).ok_or_else(|| {
                AuthorError::InvalidSpec(format!("unknown symbol `{target_symbol}`"))
            })?;
            let sym_uri = delete_symbol_from_movie(ws, smid, cid)?;
            live_symbols.remove(target_symbol);
            Ok((
                sym_uri.to_string(),
                format!("deleted symbol `{target_symbol}` (CharacterId({}))", cid.0),
            ))
        }
        RecipeStepOp::CompileNewAs3Class {
            class_qname,
            source,
            parameterized_source,
            ..
        } => {
            let effective_src = resolve_code_source(source, parameterized_source.as_deref(), params);
            compile_as3_unit_into_movie(ws, target_mid, class_qname, &effective_src)?;
            let alias = &ws.movies[&target_mid].alias;
            Ok((
                format!("swf://{alias}/as3/{class_qname}"),
                format!("compiled new AS3 class `{class_qname}`"),
            ))
        }
        RecipeStepOp::AddAs3Trait {
            member_source,
            parameterized_source,
            ..
        } => {
            let uri = step_target.resolved_uri.as_ref().ok_or_else(|| {
                AuthorError::InvalidSpec(format!("missing resolved URI for step `{}`", step.step_id))
            })?;
            let effective_src =
                resolve_code_source(member_source, parameterized_source.as_deref(), params);
            let res = ws.apply_structural_patch(
                uri,
                StructuralPatchOp::AddTrait {
                    member_source: effective_src,
                },
            )?;
            Ok((uri.to_string(), res.detail))
        }
        RecipeStepOp::RemoveAs3Trait {
            member_name,
            is_static,
            ..
        } => {
            let uri = step_target.resolved_uri.as_ref().ok_or_else(|| {
                AuthorError::InvalidSpec(format!("missing resolved URI for step `{}`", step.step_id))
            })?;
            let res = ws.apply_structural_patch(
                uri,
                StructuralPatchOp::RemoveTrait {
                    member_name: Some(member_name.clone()),
                    is_static: *is_static,
                },
            )?;
            Ok((uri.to_string(), res.detail))
        }
        RecipeStepOp::WrapAs3Method {
            mode,
            parameterized_body,
            ..
        } => {
            let uri = step_target.resolved_uri.as_ref().ok_or_else(|| {
                AuthorError::InvalidSpec(format!("missing resolved URI for step `{}`", step.step_id))
            })?;
            let eff_mode = match (mode, parameterized_body.as_deref()) {
                (
                    MethodWrapMode::Around {
                        orig_alias,
                        wrapper_body,
                    },
                    Some(tmpl),
                ) => MethodWrapMode::Around {
                    orig_alias: orig_alias.clone(),
                    wrapper_body: resolve_code_source(wrapper_body, Some(tmpl), params),
                },
                (other, _) => other.clone(),
            };
            let res = ws.apply_structural_patch(
                uri,
                StructuralPatchOp::WrapMethod {
                    function_name: None,
                    mode: eff_mode,
                },
            )?;
            Ok((uri.to_string(), res.detail))
        }
        RecipeStepOp::PatchConstant {
            expected,
            new_value,
            occurrence,
            expected_param,
            new_value_param,
            ..
        } => {
            let uri = step_target.resolved_uri.as_ref().ok_or_else(|| {
                AuthorError::InvalidSpec(format!("missing resolved URI for step `{}`", step.step_id))
            })?;
            let eff_expected = match expected_param.as_deref().and_then(|k| params.get(k)) {
                Some(pv) => pv.to_constant_value(expected)?,
                None => expected.clone(),
            };
            let eff_new = match new_value_param.as_deref().and_then(|k| params.get(k)) {
                Some(pv) => pv.to_constant_value(new_value)?,
                None => new_value.clone(),
            };
            verify_as3_slot_expected_const(ws, uri, &eff_expected)?;
            let res = ws.apply_structural_patch(
                uri,
                StructuralPatchOp::PatchConstant {
                    selector: ConstantSelector::MatchValue {
                        expected: eff_expected,
                        occurrence: *occurrence,
                    },
                    new_value: eff_new,
                },
            )?;
            Ok((uri.to_string(), res.detail))
        }
        RecipeStepOp::WriteAs3Method {
            source,
            parameterized_source,
            ..
        } => {
            let uri = step_target.resolved_uri.as_ref().ok_or_else(|| {
                AuthorError::InvalidSpec(format!("missing resolved URI for step `{}`", step.step_id))
            })?;
            let eff_src = resolve_code_source(source, parameterized_source.as_deref(), params);
            let detail = compile_as3_method_into_movie(ws, uri, &eff_src)?;
            Ok((uri.to_string(), detail))
        }
        RecipeStepOp::WriteAs3Class {
            source,
            parameterized_source,
            ..
        } => {
            let uri = step_target.resolved_uri.as_ref().ok_or_else(|| {
                AuthorError::InvalidSpec(format!("missing resolved URI for step `{}`", step.step_id))
            })?;
            let afdec_core::EntityTarget::As3 { class_name, .. } = &uri.entity else {
                return Err(AuthorError::InvalidSpec(format!(
                    "WriteAs3Class expects AS3 class URI, got `{uri}`"
                )));
            };
            let eff_src = resolve_code_source(source, parameterized_source.as_deref(), params);
            compile_as3_unit_into_movie(ws, target_mid, class_name, &eff_src)?;
            Ok((
                uri.to_string(),
                format!("recompiled AS3 class `{class_name}`"),
            ))
        }
        RecipeStepOp::WriteAs2Unit {
            source,
            parameterized_source,
            ..
        } => {
            let uri = step_target.resolved_uri.as_ref().ok_or_else(|| {
                AuthorError::InvalidSpec(format!("missing resolved URI for step `{}`", step.step_id))
            })?;
            let afdec_core::EntityTarget::As2(as2_target) = &uri.entity else {
                return Err(AuthorError::InvalidSpec(format!(
                    "WriteAs2Unit expects AS2 URI, got `{uri}`"
                )));
            };
            let eff_src = resolve_code_source(source, parameterized_source.as_deref(), params);
            let detail = write_existing_as2_unit(ws, target_mid, as2_target, &eff_src)?;
            Ok((uri.to_string(), detail))
        }
        RecipeStepOp::CreateAs2Unit {
            as2_kind,
            owner_symbol,
            frame,
            action_or_cond_index,
            source,
            parameterized_source,
            ..
        } => {
            let owner_cid = match owner_symbol {
                Some(lid) => {
                    let &(_, cid) = live_symbols.get(lid).ok_or_else(|| {
                        AuthorError::InvalidSpec(format!("unknown owner_symbol `{lid}`"))
                    })?;
                    Some(cid)
                }
                None => None,
            };
            let eff_src = resolve_code_source(source, parameterized_source.as_deref(), params);
            let (created_uri, detail) = synthesize_as2_unit_in_movie(
                ws,
                target_mid,
                *as2_kind,
                owner_cid,
                *frame,
                *action_or_cond_index,
                &eff_src,
            )?;
            Ok((created_uri.to_string(), detail))
        }
    }
}

// ============================================================================
// Detailed Code & Container Mutation Primitives
// ============================================================================

fn compile_as3_method_into_movie(
    ws: &mut WorkspaceGraph,
    uri: &AfdecUri,
    source: &str,
) -> Result<String, AuthorError> {
    let mid = ws.movie_id_by_alias(&uri.movie)?;
    let movie_arc = ws.movies[&mid].clone();
    let afdec_core::EntityTarget::As3 {
        class_name,
        member: Some(anchor),
    } = &uri.entity
    else {
        return Err(AuthorError::InvalidSpec(format!(
            "WriteAs3Method requires `as3/<Class>#<member>`, got `{uri}`"
        )));
    };
    let (abc_idx, cidx, method_idx) = movie_arc
        .resolve_as3_method(class_name, Some(anchor))
        .ok_or_else(|| {
            AuthorError::Graph(afdec_graph::GraphError::UriNotFound {
                uri: uri.to_string(),
                suggestions: Vec::new(),
            })
        })?;
    let mut working = (*movie_arc).clone();
    let mut decl = parse_method_decl(source)?;

    // If the relocated target method was renamed (e.g. obfuscated update), align `decl.name`
    // with the relocated trait's actual local name while keeping body & signature intact.
    if anchor == "constructor" {
        let (_, cls_short, _) =
            extract_qname_parts(&working.abcs[abc_idx], working.abcs[abc_idx].instances[cidx].name);
        decl.name = afdec_avm2::Ident::synthetic(cls_short);
        decl.kind = MethodKind::Constructor;
    } else if anchor == "cinit" {
        decl.name = afdec_avm2::Ident::synthetic("cinit");
        decl.kind = MethodKind::Normal;
        decl.is_static = true;
    } else {
        let raw_name = anchor
            .strip_prefix("get:")
            .or_else(|| anchor.strip_prefix("set:"))
            .unwrap_or(anchor);
        let (clean_name, _) = MovieSnapshot::parse_member_anchor(raw_name);
        decl.name = afdec_avm2::Ident::synthetic(clean_name);
    }

    let res = compile_parsed_method_with_options(
        &mut working.abcs[abc_idx],
        method_idx,
        decl,
        Some(ws.app_domains.as_ref()),
        &working.alias,
        Avm2CompileOptions {
            strict_domain: true,
        },
    )?;
    write_abc_to_swf(
        &mut working.container,
        &working.abcs[abc_idx],
        &AbcEmitOptions::default(),
    )?;
    if res.signature_changed {
        working.refresh_abc_classes_hashes(abc_idx, &[cidx], movie_arc.abcs.get(abc_idx));
    } else {
        working.refresh_as3_method_hash(abc_idx, cidx, res.method_idx);
    }
    ws.movies.insert(mid, Arc::new(working));
    ws.sync_after_as3_method_edit(mid, abc_idx, cidx, res.method_idx, res.signature_changed);
    Ok(format!(
        "compiled AS3 method `{class_name}#{anchor}` ({} bytes)",
        res.compiled_code_len
    ))
}

fn compile_as3_unit_into_movie(
    ws: &mut WorkspaceGraph,
    mid: MovieId,
    class_name: &str,
    source: &str,
) -> Result<(), AuthorError> {
    let movie_arc = ws.movies[&mid].clone();
    let mut working = (*movie_arc).clone();
    let abc_idx = if let Some((ai, _)) = working.find_as3_class(class_name) {
        ai
    } else if !working.abcs.is_empty() {
        working.abcs.len() - 1
    } else {
        // Ensure SWF version >= 9 and FileAttributes(69) at tag index 0 has action_script_3 = true
        working.container.header.version = working.container.header.version.max(9);
        let has_meta = working
            .container
            .tags
            .iter()
            .any(|t| t.code == tag_code::METADATA);
        match working.container.tags.first_mut() {
            Some(first) if first.code == tag_code::FILE_ATTRIBUTES => {
                if let TagPayload::Parsed(ref typed) = first.payload {
                    if let TypedTag::FileAttributes(mut fa) = **typed {
                        if !fa.action_script_3 {
                            fa.action_script_3 = true;
                            first.set_parsed(TypedTag::FileAttributes(fa));
                        }
                    }
                }
            }
            _ => {
                let fa_slot_id = working.container.next_root_slot_id();
                let fa = afdec_swf::tag::FileAttributesTag {
                    has_metadata: has_meta,
                    action_script_3: true,
                    use_network: true,
                    ..Default::default()
                };
                working.container.tags.insert(
                    0,
                    TagSlot::new_parsed(fa_slot_id, TypedTag::FileAttributes(fa)),
                );
            }
        }

        let slot_id = working.container.next_root_slot_id();
        let mut new_abc = AbcFileSnapshot::new_empty(AbcId(0), slot_id, "frame1");
        crate::builder::synthesize_empty_script(&mut new_abc, &working.alias)?;
        let (init_bytes, _) = emit_abc(&new_abc, &AbcEmitOptions::default())?;
        let insert_before = working
            .container
            .tags
            .iter()
            .position(|s| matches!(s.code, tag_code::SYMBOL_CLASS | tag_code::SHOW_FRAME))
            .unwrap_or_else(|| working.container.tags.len().saturating_sub(1));
        working.container.insert_tag_respecting_clusters(
            insert_before,
            TagSlot::new_parsed(
                slot_id,
                TypedTag::DoAbc2(DoAbc2Tag {
                    flags: 1,
                    name: SwfString::from_utf8("frame1"),
                    abc_data: PayloadSlice::from_owned(init_bytes),
                }),
            ),
        );
        working.abcs.push(new_abc);
        working.abcs.len() - 1
    };

    let res = compile_unit_with_options(
        &mut working.abcs[abc_idx],
        source,
        Some(ws.app_domains.as_ref()),
        &working.alias,
        Avm2CompileOptions {
            strict_domain: true,
        },
    )?;
    write_abc_to_swf(
        &mut working.container,
        &working.abcs[abc_idx],
        &AbcEmitOptions::default(),
    )?;
    let prev_abc = movie_arc.abcs.get(abc_idx);
    working.refresh_abc_classes_hashes(abc_idx, &res.class_indices, prev_abc);
    ws.movies.insert(mid, Arc::new(working));
    ws.sync_after_as3_class_or_abc_edit(mid, abc_idx, &res.class_indices, &[], prev_abc);
    Ok(())
}

fn write_existing_as2_unit(
    ws: &mut WorkspaceGraph,
    mid: MovieId,
    as2_target: &As2Target,
    source: &str,
) -> Result<String, AuthorError> {
    let movie_arc = ws.movies[&mid].clone();
    let prev_cpool = WorkspaceGraph::movie_fallback_cpool(&movie_arc);
    let prev_count = movie_arc.as2_units.len();
    let mut working = (*movie_arc).clone();
    let &uid = working.as2_target_to_unit.get(as2_target).ok_or_else(|| {
        AuthorError::InvalidSpec(format!("AS2 target `{as2_target}` not found"))
    })?;
    let cl_idx = working.as2_units[uid.0 as usize].cluster_idx;
    let swf_ver = working.container.header.version;
    let compiled = compile_and_write_entry(
        &mut working.container,
        &mut working.avm1_clusters[cl_idx],
        as2_target,
        source,
        Avm1CompileOptions {
            swf_version: swf_ver,
            use_constant_pool: swf_ver >= 5,
            deobfuscate: false,
        },
        &working.alias,
    )?;
    let owner = as2_owner_cid(as2_target);
    working.refresh_after_avm1_mutation(Some(owner));
    ws.movies.insert(mid, Arc::new(working));
    ws.sync_after_avm1_edit(
        mid,
        Some(as2_target),
        &prev_cpool,
        false,
        prev_count,
        Some(owner),
    );
    Ok(format!("compiled AS2 unit ({} bytes)", compiled.bytes.len()))
}

fn synthesize_as2_unit_in_movie(
    ws: &mut WorkspaceGraph,
    mid: MovieId,
    as2_kind: As2UnitAnchorKind,
    owner_cid: Option<CharacterId>,
    frame: Option<u16>,
    action_or_cond_index: Option<u32>,
    source: &str,
) -> Result<(CodeUri, String), AuthorError> {
    let movie_arc = ws.movies[&mid].clone();
    let prev_cpool = WorkspaceGraph::movie_fallback_cpool(&movie_arc);
    let prev_count = movie_arc.as2_units.len();
    let mut working = (*movie_arc).clone();
    let swf_ver = working.container.header.version;
    let opts = Avm1CompileOptions {
        swf_version: swf_ver,
        use_constant_pool: swf_ver >= 5,
        deobfuscate: false,
    };

    let target = match as2_kind {
        As2UnitAnchorKind::RootFrameAction => As2Target::RootFrameAction {
            frame: frame.unwrap_or(1),
            action_index: action_or_cond_index.unwrap_or(0),
        },
        As2UnitAnchorKind::SymbolInit => As2Target::SymbolInit {
            symbol: owner_cid.ok_or_else(|| {
                AuthorError::InvalidSpec("SymbolInit requires owner_symbol".to_owned())
            })?,
        },
        As2UnitAnchorKind::SymbolFrameAction => As2Target::SymbolFrameAction {
            symbol: owner_cid.ok_or_else(|| {
                AuthorError::InvalidSpec("SymbolFrameAction requires owner_symbol".to_owned())
            })?,
            frame: frame.unwrap_or(1),
            action_index: action_or_cond_index.unwrap_or(0),
        },
        As2UnitAnchorKind::ButtonCond => As2Target::ButtonCond {
            button: owner_cid.ok_or_else(|| {
                AuthorError::InvalidSpec("ButtonCond requires owner_symbol".to_owned())
            })?,
            cond_index: action_or_cond_index.unwrap_or(0),
        },
        other => {
            return Err(AuthorError::InvalidSpec(format!(
                "creating new AS2 unit of kind `{other:?}` is unsupported"
            )));
        }
    };

    let code_uri = CodeUri::as2(&working.alias, target.clone());
    let afdec_uri: AfdecUri = code_uri.clone().into();
    let prog = parse_as2_program(source)?;
    let compiled = compile_as2_program(&prog, opts, &afdec_uri)?;
    let byte_len = compiled.bytes.len();
    let payload = PayloadSlice::from_owned(compiled.bytes);

    match &target {
        As2Target::RootFrameAction { frame, .. } => {
            let pos = find_frame_show_pos(&working.container.tags, *frame)?;
            let sid = working.container.next_root_slot_id();
            working
                .container
                .insert_tag_respecting_clusters(pos, TagSlot::new_parsed(sid, TypedTag::DoAction(payload)));
        }
        As2Target::SymbolFrameAction { symbol, frame, .. } => {
            let sp = working.container.sprite_mut(*symbol).ok_or_else(|| {
                AuthorError::InvalidSpec(format!("DefineSprite({}) not found", symbol.0))
            })?;
            let pos = find_frame_show_pos(&sp.sub_tags, *frame)?;
            let sid = TagSlotId(
                sp.sub_tags.iter().map(|t| t.slot_id.0).max().unwrap_or(0) + 1,
            );
            sp.sub_tags
                .insert(pos, TagSlot::new_parsed(sid, TypedTag::DoAction(payload)));
            sp.sub_tags_dirty = true;
        }
        As2Target::SymbolInit { symbol } => {
            let pos = working
                .container
                .tags
                .iter()
                .position(|s| s.defined_ids().contains(symbol))
                .map(|p| p + 1)
                .ok_or_else(|| {
                    AuthorError::InvalidSpec(format!("symbol {} not found", symbol.0))
                })?;
            let sid = working.container.next_root_slot_id();
            working.container.insert_tag_respecting_clusters(
                pos,
                TagSlot::new_parsed(
                    sid,
                    TypedTag::DoInitAction(DoInitActionTag {
                        sprite_id: *symbol,
                        actions: payload,
                    }),
                ),
            );
        }
        As2Target::ButtonCond { button, cond_index } => {
            let mask = extract_as2_button_cond_mask(&prog)
                .unwrap_or(button_cond::OVER_DOWN_TO_OVER_UP);
            let slot_idx = working
                .symbols
                .get(button)
                .map(|e| e.tag_index)
                .ok_or_else(|| {
                    AuthorError::InvalidSpec(format!("button {} not found", button.0))
                })?;
            let slot = &mut working.container.tags[slot_idx];
            if let TagPayload::Parsed(ref mut typed) = slot.payload {
                if let TypedTag::DefineButton2(ref mut b) = Arc::make_mut(typed) {
                    let ci = *cond_index as usize;
                    if ci < b.actions.len() {
                        b.actions[ci] = ButtonCondAction {
                            conditions: mask,
                            action_bytes: payload,
                        };
                    } else {
                        b.actions.push(ButtonCondAction {
                            conditions: mask,
                            action_bytes: payload,
                        });
                    }
                    slot.dirty = true;
                }
            }
        }
        _ => {}
    }

    reindex_movie_symbols_and_bindings(&mut working);
    working.avm1_clusters = extract_clusters_from_swf(&mut working.container)?;
    let owner = as2_owner_cid(&target);
    working.refresh_after_avm1_mutation(Some(owner));
    ws.movies.insert(mid, Arc::new(working));
    ws.sync_after_avm1_edit(mid, Some(&target), &prev_cpool, true, prev_count, Some(owner));
    Ok((code_uri, format!("created AS2 unit ({byte_len} bytes)")))
}

fn apply_declarative_timeline_ops(
    ws: &mut WorkspaceGraph,
    sym_uri: &SymbolUri,
    target_mid: MovieId,
    ops: &[DeclarativeTimelineOp],
    live_symbols: &FxHashMap<LogicalSymbolId, (MovieId, CharacterId)>,
) -> Result<afdec_graph::TimelineModel, AuthorError> {
    // Pre-resolve all `LogicalSymbolId`s outside the closure
    let mut resolved_children: FxHashMap<String, CharacterId> = FxHashMap::default();
    for op in ops {
        let lid_opt = match op {
            DeclarativeTimelineOp::UpsertTrack { child_symbol, .. } => Some(child_symbol),
            DeclarativeTimelineOp::UpdateTrack {
                new_child_symbol: Some(cs),
                ..
            } => Some(cs),
            _ => None,
        };
        if let Some(lid) = lid_opt {
            let &(smid, cid) = live_symbols.get(lid).ok_or_else(|| {
                AuthorError::InvalidSpec(format!(
                    "timeline mutation references unknown logical symbol `{lid}`"
                ))
            })?;
            if smid != target_mid {
                return Err(AuthorError::InvalidSpec(format!(
                    "timeline in movie {:?} cannot directly place non-imported symbol `{lid}` from movie {:?}",
                    target_mid, smid
                )));
            }
            resolved_children.insert(lid.clone(), cid);
        }
    }

    let updated = ws.mutate_timeline(sym_uri, |tl| {
        for op in ops {
            match op {
                DeclarativeTimelineOp::SetFrameCount { frame_count } => {
                    tl.frame_count = (*frame_count).max(1);
                    tl.dirty = true;
                }
                DeclarativeTimelineOp::AddFrameLabel {
                    frame,
                    name,
                    is_anchor,
                } => {
                    tl.add_frame_label(*frame, name.clone(), *is_anchor);
                }
                DeclarativeTimelineOp::RemoveFrameLabel { frame, name } => {
                    let before = tl.labels.len();
                    tl.labels
                        .retain(|l| !(l.frame == *frame && l.name == *name));
                    if tl.labels.len() != before {
                        tl.dirty = true;
                    }
                }
                DeclarativeTimelineOp::RemoveTrack {
                    depth,
                    start_frame,
                    instance_name,
                } => {
                    let tid_opt = find_timeline_track_id(
                        tl,
                        *depth,
                        *start_frame,
                        instance_name.as_deref(),
                    );
                    if let Some(tid) = tid_opt {
                        tl.remove_track(tid);
                    }
                }
                DeclarativeTimelineOp::UpsertTrack {
                    depth,
                    child_symbol,
                    class_name,
                    has_image,
                    instance_name,
                    start_frame,
                    end_frame,
                    clip_depth,
                    keyframes,
                } => {
                    let cid = resolved_children[child_symbol];
                    if *end_frame > tl.frame_count {
                        tl.frame_count = *end_frame;
                    }
                    // Remove any overlapping track at `depth` in `start_frame..=end_frame` if replacing
                    let overlapping: Vec<TrackId> = tl
                        .tracks
                        .iter()
                        .filter(|t| {
                            t.depth == *depth
                                && t.start_frame <= *end_frame
                                && *start_frame <= t.end_frame
                        })
                        .map(|t| t.track_id)
                        .collect();
                    for otid in overlapping {
                        tl.remove_track(otid);
                    }
                    let first_kf = keyframes
                        .first()
                        .cloned()
                        .unwrap_or_else(|| TrackKeyframe::empty(*start_frame));
                    let tid = tl.add_track(
                        *depth,
                        cid,
                        instance_name.clone(),
                        *start_frame,
                        *end_frame,
                        *clip_depth,
                        first_kf,
                    )?;
                    if let Some(tr) = tl.tracks.iter_mut().find(|t| t.track_id == tid) {
                        tr.class_name = class_name.clone();
                        tr.has_image = *has_image;
                    }
                    for kf in keyframes.iter().skip(1) {
                        tl.set_keyframe(tid, kf.clone())?;
                    }
                }
                DeclarativeTimelineOp::UpdateTrack {
                    depth,
                    start_frame,
                    match_instance_name,
                    new_child_symbol,
                    new_instance_name,
                    new_end_frame,
                    new_clip_depth,
                    keyframes,
                } => {
                    let tid = find_timeline_track_id(
                        tl,
                        *depth,
                        *start_frame,
                        match_instance_name.as_deref(),
                    )
                    .ok_or_else(|| {
                        afdec_graph::GraphError::InvalidOperation(format!(
                            "timeline track at depth={depth}, start_frame={start_frame} not found in `{sym_uri}`"
                        ))
                    })?;
                    if let Some(tr) = tl.tracks.iter_mut().find(|t| t.track_id == tid) {
                        if let Some(ref lid) = new_child_symbol {
                            tr.character_id = resolved_children[lid];
                        }
                        if let Some(ref nn) = new_instance_name {
                            tr.instance_name = nn.clone();
                        }
                        if let Some(ef) = new_end_frame {
                            tr.end_frame = *ef;
                            if *ef > tl.frame_count {
                                tl.frame_count = *ef;
                            }
                        }
                        if let Some(cd) = new_clip_depth {
                            tr.clip_depth = *cd;
                        }
                        tr.keyframes.clear();
                        tl.dirty = true;
                    }
                    for kf in keyframes {
                        tl.set_keyframe(tid, kf.clone())?;
                    }
                }
            }
        }
        Ok(())
    })?;

    Ok(updated)
}

fn find_timeline_track_id(
    tl: &afdec_graph::TimelineModel,
    depth: u16,
    start_frame: u16,
    instance_name: Option<&str>,
) -> Option<TrackId> {
    if let Some(tr) = tl
        .tracks
        .iter()
        .find(|t| t.depth == depth && t.start_frame == start_frame)
    {
        return Some(tr.track_id);
    }
    if let Some(want_name) = instance_name {
        if !want_name.is_empty() {
            let matches: Vec<TrackId> = tl
                .tracks
                .iter()
                .filter(|t| t.instance_name.as_deref() == Some(want_name))
                .map(|t| t.track_id)
                .collect();
            if matches.len() == 1 {
                return Some(matches[0]);
            }
        }
    }
    None
}

fn create_sprite_in_movie(
    ws: &mut WorkspaceGraph,
    mid: MovieId,
    frame_count: u16,
) -> Result<(SymbolUri, CharacterId), AuthorError> {
    let movie_arc = ws.movies[&mid].clone();
    let mut working = (*movie_arc).clone();
    let cid = working.container.allocator.allocate().ok_or_else(|| {
        AuthorError::InvalidSpec("CharacterIdAllocator exhausted (65535)".to_owned())
    })?;
    let fc = frame_count.max(1);
    let mut sub_tags = Vec::with_capacity(fc as usize + 1);
    for i in 0..fc {
        sub_tags.push(TagSlot::new_parsed(
            TagSlotId(i as u32 + 1),
            TypedTag::ShowFrame,
        ));
    }
    sub_tags.push(TagSlot::new_parsed(
        TagSlotId(fc as u32 + 1),
        TypedTag::End,
    ));
    let sp = DefineSpriteTag {
        id: cid,
        frame_count: fc,
        sub_tags,
        sub_tags_dirty: true,
        trailing_bytes: None,
    };
    let insert_pos = first_show_frame_pos(&working.container.tags);
    let sid = working.container.next_root_slot_id();
    working
        .container
        .insert_tag_respecting_clusters(insert_pos, TagSlot::new_parsed(sid, TypedTag::DefineSprite(sp)));
    reindex_movie_symbols_and_bindings(&mut working);
    if let Some(sp_ref) = working.container.sprite(cid) {
        let tl = TimelineLifter::lift_sprite(sp_ref, &working.alias);
        Arc::make_mut(&mut working.timelines).insert(cid, tl);
    }
    working.refresh_symbol_hash(cid);
    let uri = SymbolUri::from_id(&working.alias, cid);
    ws.movies.insert(mid, Arc::new(working));
    ws.sync_after_symbol_configured(mid, cid, &[], &[]);
    Ok((uri, cid))
}

fn configure_symbol_in_movie(
    ws: &mut WorkspaceGraph,
    mid: MovieId,
    cid: CharacterId,
    set_as3_class: Option<&Option<String>>,
    set_export_names: Option<&Vec<String>>,
    set_scaling_grid_px: Option<&Option<RectPx>>,
) -> Result<SymbolUri, AuthorError> {
    let movie_arc = ws.movies[&mid].clone();
    let mut working = (*movie_arc).clone();
    let mut changed_cls = Vec::new();
    let mut changed_exps = Vec::new();

    if let Some(cls_opt) = set_as3_class {
        if let Some(prev) = working.as3_symbol_bindings.get(&cid) {
            changed_cls.push(prev.clone());
        }
        if let Some(ref next) = cls_opt {
            changed_cls.push(next.clone());
        }
        set_movie_symbol_class_binding(&mut working, cid, cls_opt.as_deref());
    }
    if let Some(exps) = set_export_names {
        if let Some(prev) = working.as2_exports.get(&cid) {
            changed_exps.extend(prev.iter().cloned());
        }
        changed_exps.extend(exps.iter().cloned());
        set_movie_export_names(&mut working, cid, exps);
    }
    if let Some(grid_opt) = set_scaling_grid_px {
        working.container.tags.retain(|slot| {
            if let TagPayload::Parsed(ref t) = slot.payload {
                if let TypedTag::DefineScalingGrid(ref g) = **t {
                    return g.character_id != cid;
                }
            }
            true
        });
        if let Some(px) = grid_opt {
            let rect = px.to_rect_twips();
            working.scaling_grids.insert(cid, rect);
            let pos = working
                .container
                .tags
                .iter()
                .position(|s| s.defined_ids().contains(&cid))
                .map(|p| p + 1)
                .unwrap_or_else(|| first_show_frame_pos(&working.container.tags));
            let sid = working.container.next_root_slot_id();
            working.container.insert_tag_respecting_clusters(
                pos,
                TagSlot::new_parsed(
                    sid,
                    TypedTag::DefineScalingGrid(DefineScalingGridTag {
                        character_id: cid,
                        splitter: rect,
                    }),
                ),
            );
        } else {
            working.scaling_grids.remove(&cid);
        }
    }

    reindex_movie_symbols_and_bindings(&mut working);
    working.refresh_symbol_hash(cid);
    let uri = if cid.is_stage() {
        SymbolUri::stage(&working.alias)
    } else {
        SymbolUri::from_id(&working.alias, cid)
    };
    ws.movies.insert(mid, Arc::new(working));
    ws.sync_after_symbol_configured(mid, cid, &changed_cls, &changed_exps);
    Ok(uri)
}

fn delete_symbol_from_movie(
    ws: &mut WorkspaceGraph,
    mid: MovieId,
    cid: CharacterId,
) -> Result<SymbolUri, AuthorError> {
    if cid.is_stage() {
        return Err(AuthorError::InvalidSpec(
            "cannot delete root Stage symbol".to_owned(),
        ));
    }
    let movie_arc = ws.movies[&mid].clone();
    if movie_arc.imports.contains_key(&cid) {
        return Err(AuthorError::InvalidSpec(format!(
            "cannot delete ImportAssets symbol CharacterId({})",
            cid.0
        )));
    }
    for slot in &movie_arc.container.tags {
        if slot.defined_ids().contains(&cid)
            || matches!(
                slot.code,
                tag_code::SYMBOL_CLASS | tag_code::EXPORT_ASSETS | tag_code::DEFINE_SCALING_GRID
            )
        {
            continue;
        }
        if slot.referenced_ids().contains(&cid) || slot.shape_bitmap_refs().contains(&cid) {
            return Err(AuthorError::InvalidSpec(format!(
                "cannot delete CharacterId({}): still referenced by tag code {}",
                cid.0, slot.code
            )));
        }
    }

    let old_cls = movie_arc.as3_symbol_bindings.get(&cid).cloned();
    let old_exps = movie_arc.as2_exports.get(&cid).cloned().unwrap_or_default();
    let old_edit_vars: Vec<(String, String)> = movie_arc
        .edit_text_vars
        .iter()
        .filter(|(id, _, _)| *id == cid)
        .map(|(_, r, l)| (r.clone(), l.clone()))
        .collect();
    let prev_as2_count = movie_arc.as2_units.len();
    let has_owned_as2 = movie_arc
        .as2_units
        .iter()
        .any(|u| as2_owner_cid(&u.target) == cid);
    let prev_cpool = if has_owned_as2 {
        WorkspaceGraph::movie_fallback_cpool(&movie_arc)
    } else {
        Vec::new()
    };

    let mut working = (*movie_arc).clone();
    working
        .container
        .tags
        .retain(|s| !s.defined_ids().contains(&cid));
    set_movie_symbol_class_binding(&mut working, cid, None);
    set_movie_export_names(&mut working, cid, &[]);
    working.container.tags.retain(|slot| {
        if let TagPayload::Parsed(ref t) = slot.payload {
            if let TypedTag::DefineScalingGrid(ref g) = **t {
                return g.character_id != cid;
            }
        }
        true
    });
    working.symbols.remove(&cid);
    Arc::make_mut(&mut working.timelines).remove(&cid);
    working.scaling_grids.remove(&cid);
    working.font_names.remove(&cid);
    if working.font_code_tables.contains_key(&cid) {
        Arc::make_mut(&mut working.font_code_tables).remove(&cid);
    }
    working.edit_text_vars.retain(|(id, _, _)| *id != cid);
    working.container.allocator.free(cid);
    reindex_movie_symbols_and_bindings(&mut working);
    if has_owned_as2 {
        working
            .container
            .cluster_constraints
            .retain(|c| c.timeline_owner != cid);
        working.avm1_clusters = extract_clusters_from_swf(&mut working.container)?;
        working.refresh_after_avm1_mutation(None);
    }
    let removed_uri = AfdecUri::symbol_id(&working.alias, cid);
    Arc::make_mut(&mut working.entity_hashes).remove(&removed_uri);
    let sym_uri = SymbolUri::from_id(&working.alias, cid);
    ws.movies.insert(mid, Arc::new(working));
    ws.sync_after_symbol_deleted(
        mid,
        cid,
        old_cls.as_deref(),
        &old_exps,
        &old_edit_vars,
        has_owned_as2,
        prev_as2_count,
        &prev_cpool,
    );
    Ok(sym_uri)
}

fn upsert_bitmap_in_movie(
    ws: &mut WorkspaceGraph,
    mid: MovieId,
    existing_cid: Option<CharacterId>,
    payload: &BitmapAssetPayload,
) -> Result<(SymbolUri, CharacterId), AuthorError> {
    let movie_arc = ws.movies[&mid].clone();
    let mut working = (*movie_arc).clone();
    let cid = match existing_cid {
        Some(c) => c,
        None => working.container.allocator.allocate().ok_or_else(|| {
            AuthorError::InvalidSpec("CharacterIdAllocator exhausted (65535)".to_owned())
        })?,
    };
    let typed_tag = build_bitmap_tag(cid, payload)?;
    upsert_raw_asset_tag(&mut working, cid, SymbolKind::Bitmap, typed_tag)?;
    working.refresh_symbol_hash(cid);
    let uri = SymbolUri::from_id(&working.alias, cid);
    ws.movies.insert(mid, Arc::new(working));
    Ok((uri, cid))
}

fn upsert_binary_in_movie(
    ws: &mut WorkspaceGraph,
    mid: MovieId,
    existing_cid: Option<CharacterId>,
    reserved: u32,
    data: Vec<u8>,
) -> Result<(SymbolUri, CharacterId), AuthorError> {
    let movie_arc = ws.movies[&mid].clone();
    let mut working = (*movie_arc).clone();
    let cid = match existing_cid {
        Some(c) => c,
        None => working.container.allocator.allocate().ok_or_else(|| {
            AuthorError::InvalidSpec("CharacterIdAllocator exhausted (65535)".to_owned())
        })?,
    };
    let tag = TypedTag::DefineBinaryData(DefineBinaryDataTag {
        id: cid,
        reserved,
        data: PayloadSlice::from_owned(data),
    });
    upsert_raw_asset_tag(&mut working, cid, SymbolKind::BinaryData, tag)?;
    working.refresh_symbol_hash(cid);
    let uri = SymbolUri::from_id(&working.alias, cid);
    ws.movies.insert(mid, Arc::new(working));
    Ok((uri, cid))
}

fn upsert_raw_asset_tag(
    working: &mut MovieSnapshot,
    cid: CharacterId,
    kind: SymbolKind,
    tag: TypedTag,
) -> Result<(), AuthorError> {
    if let Some(ent) = working.symbols.get(&cid).copied() {
        let slot = working
            .container
            .tags
            .iter_mut()
            .find(|s| s.slot_id == ent.slot_id)
            .ok_or_else(|| {
                AuthorError::InvalidSpec(format!("missing asset tag slot for CharacterId({})", cid.0))
            })?;
        slot.set_parsed(tag);
    } else {
        let pos = first_show_frame_pos(&working.container.tags);
        let sid = working.container.next_root_slot_id();
        working
            .container
            .insert_tag_respecting_clusters(pos, TagSlot::new_parsed(sid, tag));
    }
    reindex_movie_symbols_and_bindings(working);
    if let Some(idx) = working
        .container
        .tags
        .iter()
        .position(|s| s.defined_ids().contains(&cid))
    {
        working.symbols.insert(
            cid,
            SymbolEntry {
                kind,
                tag_index: idx,
                slot_id: working.container.tags[idx].slot_id,
            },
        );
    }
    Ok(())
}

// ============================================================================
// Mandatory Static Multi-Layer Verifier (`avmplus` + AVM1 + SWF + Layer 1)
// ============================================================================

fn verify_touched_movies_strict(
    ws: &WorkspaceGraph,
    touched_movies: &BTreeSet<MovieId>,
) -> VerifyReport {
    let mut combined = VerifyReport::from_diagnostics(0, 0, Vec::new());

    for &mid in touched_movies {
        let Some(movie) = ws.movies.get(&mid) else {
            continue;
        };

        // 1. Layer 0 SWF binary topology & Define-Before-Use verification
        combined.merge(verify_container(&movie.container, &movie.alias));

        // 2. Layer 1 SymbolClass & Timeline depth/frame invariants
        let mut l1_diags = Vec::new();
        let mut l1_checked = 0u32;
        for (&cid, class_qname) in &movie.as3_symbol_bindings {
            l1_checked += 1;
            let uri = if cid.is_stage() {
                AfdecUri::stage(&movie.alias)
            } else {
                AfdecUri::symbol_id(&movie.alias, cid)
            };
            if !cid.is_stage() && !movie.symbols.contains_key(&cid) {
                l1_diags.push(Diagnostic::error(
                    "SWF_DANGLING_SYMBOL_CLASS",
                    uri.clone(),
                    format!(
                        "SymbolClass binds CharacterId({}) -> `{class_qname}`, but symbol is undefined",
                        cid.0
                    ),
                ));
            }
            match inspect_class_binding(&movie.abcs, class_qname, Some(ws.app_domains.as_ref())) {
                Some(insp) => {
                    if insp.is_interface {
                        l1_diags.push(Diagnostic::error(
                            "SWF_INVALID_SYMBOL_CLASS",
                            uri,
                            format!("SymbolClass cannot bind interface `{class_qname}`"),
                        ));
                    } else if cid.is_stage() {
                        if insp.ctor_min_args > 0 {
                            l1_diags.push(Diagnostic::error(
                                "SWF_INVALID_DOCUMENT_CLASS",
                                uri,
                                format!(
                                    "Root document class `{class_qname}` requires {} constructor arg(s) (#1063)",
                                    insp.ctor_min_args
                                ),
                            ));
                        } else if insp.chain_complete_to_object && !insp.inherits_sprite {
                            l1_diags.push(Diagnostic::error(
                                "SWF_INVALID_DOCUMENT_CLASS",
                                uri,
                                format!(
                                    "Root document class `{class_qname}` must inherit from `flash.display.Sprite` (#2023)"
                                ),
                            ));
                        }
                    }
                }
                None => {
                    l1_diags.push(Diagnostic::error(
                        "SWF_DANGLING_SYMBOL_CLASS",
                        uri,
                        format!(
                            "SymbolClass binds `{class_qname}`, which does not exist in ApplicationDomain"
                        ),
                    ));
                }
            }
        }
        for (&owner_cid, tl) in &*movie.timelines {
            l1_checked += 1;
            if let Err(err) = tl.validate() {
                let uri = if owner_cid.is_stage() {
                    AfdecUri::stage(&movie.alias)
                } else {
                    AfdecUri::symbol_id(&movie.alias, owner_cid)
                };
                l1_diags.push(Diagnostic::error(
                    "SWF_TIMELINE_INVARIANT",
                    uri,
                    err.to_string(),
                ));
            }
        }
        if l1_checked > 0 || !l1_diags.is_empty() {
            combined.merge(VerifyReport::from_diagnostics(l1_checked, 0, l1_diags));
        }

        // 3. Layer 2 AVM2 full `avmplus` trait + method body dataflow verification
        for abc in &movie.abcs {
            combined.merge(verify_abc(
                abc,
                Some(ws.app_domains.as_ref()),
                &movie.alias,
            ));
        }

        // 4. Layer 2 AVM1 cluster verification
        for cluster in &movie.avm1_clusters {
            combined.merge(afdec_avm1::verify_cluster(cluster, &movie.alias, false));
        }
    }

    combined
}

// ============================================================================
// Helper Functions: Anchors, AST Scrubbing, Parameter Substitution & Base64
// ============================================================================

fn build_as3_class_anchor(
    ws: &WorkspaceGraph,
    movie: &MovieSnapshot,
    abc: &AbcFileSnapshot,
    cidx: usize,
    qname: &str,
) -> CodeTargetAnchor {
    let inst = &abc.instances[cidx];
    let cls = &abc.classes[cidx];
    let mut called = BTreeSet::new();
    let mut reads = BTreeSet::new();
    let mut writes = BTreeSet::new();
    let mut strs = BTreeSet::new();
    let mut nums = BTreeSet::new();

    let mut methods = vec![inst.iinit, cls.cinit];
    let mut member_names = BTreeSet::new();
    for tr in inst.traits.iter().chain(cls.traits.iter()) {
        let (_, lname, _) = extract_qname_parts(abc, tr.name);
        if !lname.is_empty() {
            member_names.insert(lname.as_str().to_owned());
        }
        if let Some(m) = trait_method_idx(tr) {
            methods.push(m);
        }
        if let Some(cv) = extract_trait_const_value(abc, tr) {
            record_const_val_literal(&cv, &mut strs, &mut nums);
        }
    }
    for m in methods {
        collect_as3_method_features(ws, movie, abc, m, &mut called, &mut reads, &mut writes, &mut strs, &mut nums);
    }

    let sup_type = (inst.super_name != 0)
        .then(|| format_multiname_qname(abc, inst.super_name))
        .filter(|s| !s.is_empty());
    let iface_types: Vec<String> = inst
        .interfaces
        .iter()
        .map(|&i| format_multiname_qname(abc, i))
        .collect();

    let called_v: Vec<String> = called.into_iter().take(64).collect();
    let reads_v: Vec<String> = reads.into_iter().take(64).collect();
    let writes_v: Vec<String> = writes.into_iter().take(64).collect();
    let nb_fp = hash_neighborhood(&called_v, &reads_v, &writes_v);

    CodeTargetAnchor {
        movie_anchor: build_movie_target_anchor(movie),
        member_kind: CodeMemberKind::As3Class,
        class_qname: Some(qname.to_owned()),
        member_name: None,
        is_static: false,
        as2_kind: None,
        owner_symbol: None,
        frame: None,
        action_or_cond_index: None,
        depth: None,
        event_name: None,
        param_types: iface_types,
        return_or_value_type: sup_type,
        min_args: None,
        has_rest: false,
        called_methods: called_v,
        read_properties: reads_v,
        written_properties: writes_v,
        neighborhood_fingerprint: nb_fp,
        string_literals: strs.into_iter().take(48).collect(),
        numeric_literals: nums.into_iter().take(48).collect(),
        declared_functions: member_names.into_iter().collect(),
        canonical_semantic_hash: canonical_as3_class_fingerprint(abc, cidx).unwrap_or_default(),
    }
}

#[allow(clippy::too_many_arguments)]
fn build_as3_slot_anchor(
    _ws: &WorkspaceGraph,
    movie: &MovieSnapshot,
    abc: &AbcFileSnapshot,
    _cidx: usize,
    qname: &str,
    member_name: &str,
    is_static: bool,
    tr: &TraitInfo,
) -> CodeTargetAnchor {
    let member_kind = if matches!(tr.data, TraitData::Const { .. }) {
        CodeMemberKind::As3Const
    } else {
        CodeMemberKind::As3Slot
    };
    let val_type = format_multiname_qname(abc, trait_type_mn(tr));
    let mut strs = BTreeSet::new();
    let mut nums = BTreeSet::new();
    if let Some(cv) = extract_trait_const_value(abc, tr) {
        record_const_val_literal(&cv, &mut strs, &mut nums);
    }
    let mut h = Hasher::new();
    h.update(b"afdec.recipe.slot.v1:");
    h.update(qname.as_bytes());
    h.update(&[0, u8::from(is_static), u8::from(member_kind == CodeMemberKind::As3Const)]);
    h.update(member_name.as_bytes());
    h.update(&[0]);
    h.update(val_type.as_bytes());
    let _ = serde_json::to_writer(&mut h, &(&strs, &nums));

    CodeTargetAnchor {
        movie_anchor: build_movie_target_anchor(movie),
        member_kind,
        class_qname: Some(qname.to_owned()),
        member_name: Some(member_name.to_owned()),
        is_static,
        as2_kind: None,
        owner_symbol: None,
        frame: None,
        action_or_cond_index: None,
        depth: None,
        event_name: None,
        param_types: Vec::new(),
        return_or_value_type: Some(val_type),
        min_args: None,
        has_rest: false,
        called_methods: Vec::new(),
        read_properties: Vec::new(),
        written_properties: Vec::new(),
        neighborhood_fingerprint: hash_neighborhood(&[], &[], &[]),
        string_literals: strs.into_iter().collect(),
        numeric_literals: nums.into_iter().collect(),
        declared_functions: Vec::new(),
        canonical_semantic_hash: h.finalize().to_hex().to_string(),
    }
}

#[allow(clippy::too_many_arguments)]
fn build_as3_method_anchor(
    ws: &WorkspaceGraph,
    movie: &MovieSnapshot,
    abc: &AbcFileSnapshot,
    _cidx: usize,
    qname: &str,
    member_name: &str,
    member_kind: CodeMemberKind,
    is_static: bool,
    method_idx: u32,
) -> CodeTargetAnchor {
    let (param_types, ret_type, min_args, has_rest) = match abc.methods.get(method_idx as usize) {
        Some(m) => {
            let pts: Vec<String> = m
                .param_types
                .iter()
                .map(|&pt| format_multiname_qname(abc, pt))
                .collect();
            let ret = format_multiname_qname(abc, m.return_type);
            let opt_len = m.options.as_ref().map_or(0, Vec::len);
            let min_a = pts.len().saturating_sub(opt_len) as u32;
            let rest = m.flags.contains(afdec_avm2::MethodFlags::NEED_REST);
            (pts, Some(ret), Some(min_a), rest)
        }
        None => (Vec::new(), None, None, false),
    };

    let mut called = BTreeSet::new();
    let mut reads = BTreeSet::new();
    let mut writes = BTreeSet::new();
    let mut strs = BTreeSet::new();
    let mut nums = BTreeSet::new();
    collect_as3_method_features(
        ws,
        movie,
        abc,
        method_idx,
        &mut called,
        &mut reads,
        &mut writes,
        &mut strs,
        &mut nums,
    );

    let called_v: Vec<String> = called.into_iter().take(64).collect();
    let reads_v: Vec<String> = reads.into_iter().take(64).collect();
    let writes_v: Vec<String> = writes.into_iter().take(64).collect();
    let nb_fp = hash_neighborhood(&called_v, &reads_v, &writes_v);

    CodeTargetAnchor {
        movie_anchor: build_movie_target_anchor(movie),
        member_kind,
        class_qname: Some(qname.to_owned()),
        member_name: Some(member_name.to_owned()),
        is_static,
        as2_kind: None,
        owner_symbol: None,
        frame: None,
        action_or_cond_index: None,
        depth: None,
        event_name: None,
        param_types,
        return_or_value_type: ret_type,
        min_args,
        has_rest,
        called_methods: called_v,
        read_properties: reads_v,
        written_properties: writes_v,
        neighborhood_fingerprint: nb_fp,
        string_literals: strs.into_iter().take(48).collect(),
        numeric_literals: nums.into_iter().take(48).collect(),
        declared_functions: Vec::new(),
        canonical_semantic_hash: canonical_as3_method_fingerprint(abc, method_idx),
    }
}

#[allow(clippy::too_many_arguments)]
fn collect_as3_method_features(
    ws: &WorkspaceGraph,
    movie: &MovieSnapshot,
    abc: &AbcFileSnapshot,
    method_idx: u32,
    called: &mut BTreeSet<String>,
    reads: &mut BTreeSet<String>,
    writes: &mut BTreeSet<String>,
    strs: &mut BTreeSet<String>,
    nums: &mut BTreeSet<i64>,
) {
    // Include resolved XrefGraph edges for semantic target precision
    let node = XrefNodeId::As3Method(
        movie.movie_id,
        abc.abc_id,
        afdec_core::MethodId(method_idx),
    );
    for edge in ws.xref.outgoing(&node) {
        match edge.kind {
            XrefEdgeKind::CallsMethod => {
                if let Some(ref hint) = edge.location_hint {
                    called.insert(hint.clone());
                }
            }
            XrefEdgeKind::ReadsProp => {
                if let XrefNodeId::As3Slot(_, _, _, ref slot_name) = edge.to {
                    reads.insert(slot_name.clone());
                }
            }
            XrefEdgeKind::WritesProp => {
                if let XrefNodeId::As3Slot(_, _, _, ref slot_name) = edge.to {
                    writes.insert(slot_name.clone());
                }
            }
            _ => {}
        }
    }

    let Some((_, body)) = abc.body_for_method(method_idx) else {
        return;
    };
    let Ok(decoded) = decode_instructions(body.code_bytes(&abc.backing_bytes)) else {
        return;
    };
    for ins in &decoded {
        match ins.op {
            Avm2Op::PushByte(b) => {
                nums.insert(i64::from(b));
            }
            Avm2Op::PushShort(s) => {
                nums.insert(i64::from(s));
            }
            Avm2Op::PushInt(idx) if idx != 0 => {
                if let Ok(v) = abc.cpool.get_int(idx) {
                    nums.insert(i64::from(v));
                }
            }
            Avm2Op::PushUint(idx) if idx != 0 => {
                if let Ok(v) = abc.cpool.get_uint(idx) {
                    nums.insert(i64::from(v));
                }
            }
            Avm2Op::PushDouble(idx) if idx != 0 => {
                if let Ok(bits) = abc.cpool.get_double_bits(idx) {
                    let f = f64::from_bits(bits);
                    if f.is_finite()
                        && f.fract() == 0.0
                        && (i64::MIN as f64..=i64::MAX as f64).contains(&f)
                    {
                        nums.insert(f as i64);
                    }
                }
            }
            Avm2Op::PushString(idx) if idx != 0 => {
                if let Ok(Some(s)) = abc.cpool.get_string(idx) {
                    if !s.is_empty() {
                        strs.insert(s.as_str().to_owned());
                    }
                }
            }
            Avm2Op::CallProperty { multiname, .. }
            | Avm2Op::CallPropVoid { multiname, .. }
            | Avm2Op::CallPropLex { multiname, .. }
            | Avm2Op::CallSuper { multiname, .. }
            | Avm2Op::CallSuperVoid { multiname, .. } => {
                if let Some(name) = multiname_local_str(abc, multiname) {
                    called.insert(name);
                }
            }
            Avm2Op::ConstructProp { multiname, .. } => {
                if let Some(name) = multiname_local_str(abc, multiname) {
                    called.insert(format!("new:{name}"));
                }
            }
            Avm2Op::GetProperty(mn) | Avm2Op::GetLex(mn) | Avm2Op::GetSuper(mn) => {
                if let Some(name) = multiname_local_str(abc, mn) {
                    reads.insert(name);
                }
            }
            Avm2Op::SetProperty(mn) | Avm2Op::InitProperty(mn) | Avm2Op::SetSuper(mn) => {
                if let Some(name) = multiname_local_str(abc, mn) {
                    writes.insert(name);
                }
            }
            _ => {}
        }
    }
}

fn build_as2_unit_anchor(
    ws: &WorkspaceGraph,
    movie: &MovieSnapshot,
    uid: afdec_core::As2UnitId,
    sym_builder: &mut SymbolAnchorBuilder<'_>,
) -> Result<CodeTargetAnchor, AuthorError> {
    let mut anchor = build_as2_candidate_anchor(ws, movie, uid);
    let unit = &movie.as2_units[uid.0 as usize];
    if let (_, Some(owner_cid), _, _, _, _) = decompose_as2_target(&unit.target) {
        anchor.owner_symbol = Some(sym_builder.ensure_base_symbol(movie.movie_id, owner_cid)?);
    }
    Ok(anchor)
}

fn build_as2_candidate_anchor(
    ws: &WorkspaceGraph,
    movie: &MovieSnapshot,
    uid: afdec_core::As2UnitId,
) -> CodeTargetAnchor {
    let unit = &movie.as2_units[uid.0 as usize];
    let (as2_kind, _, frame, idx, depth, event_name) = decompose_as2_target(&unit.target);

    let mut called = BTreeSet::new();
    let mut reads = BTreeSet::new();
    let mut writes = BTreeSet::new();
    let mut strs = BTreeSet::new();
    let mut nums = BTreeSet::new();
    let mut funcs = BTreeSet::new();

    for edge in ws.xref.outgoing(&XrefNodeId::As2Unit(movie.movie_id, uid)) {
        if let XrefNodeId::As2Identifier(ref id) = edge.to {
            match edge.kind {
                XrefEdgeKind::CallsMethod => {
                    called.insert(id.clone());
                }
                XrefEdgeKind::ReadsProp => {
                    reads.insert(id.clone());
                }
                XrefEdgeKind::WritesProp => {
                    writes.insert(id.clone());
                }
                _ => {}
            }
        }
    }

    let mut body_hash = Hasher::new();
    body_hash.update(b"afdec.recipe.as2.char_id_free.v1:");
    let _ = serde_json::to_writer(&mut body_hash, &(as2_kind, frame, depth, &event_name));

    if let Some(cl) = movie.avm1_clusters.get(unit.cluster_idx) {
        if let Some(ref cfg) = cl.cfg {
            let mut active_cpool = WorkspaceGraph::movie_fallback_cpool(movie);
            for dec in cfg.instructions.values() {
                match &dec.action {
                    Avm1Action::ConstantPool(p) => {
                        active_cpool = p.clone();
                    }
                    Avm1Action::Push(vals) => {
                        body_hash.update(&[0x96]);
                        for pv in vals {
                            match pv {
                                Avm1PushValue::Int(v) => {
                                    nums.insert(i64::from(*v));
                                    body_hash.update(&v.to_le_bytes());
                                }
                                Avm1PushValue::Double(bits) => {
                                    let f = f64::from_bits(*bits);
                                    if f.is_finite()
                                        && f.fract() == 0.0
                                        && (i64::MIN as f64..=i64::MAX as f64).contains(&f)
                                    {
                                        nums.insert(f as i64);
                                    }
                                    body_hash.update(&bits.to_le_bytes());
                                }
                                Avm1PushValue::String(s) => {
                                    if !s.is_empty() {
                                        strs.insert(s.as_str().to_owned());
                                    }
                                    body_hash.update(s.raw_bytes());
                                }
                                Avm1PushValue::Constant8(i) => {
                                    if let Some(s) = active_cpool.get(usize::from(*i)) {
                                        if !s.is_empty() {
                                            strs.insert(s.as_str().to_owned());
                                        }
                                        body_hash.update(s.raw_bytes());
                                    }
                                }
                                Avm1PushValue::Constant16(i) => {
                                    if let Some(s) = active_cpool.get(usize::from(*i)) {
                                        if !s.is_empty() {
                                            strs.insert(s.as_str().to_owned());
                                        }
                                        body_hash.update(s.raw_bytes());
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    Avm1Action::DefineFunction { name, .. } => {
                        if !name.is_empty() {
                            funcs.insert(name.as_str().to_owned());
                        }
                        body_hash.update(name.raw_bytes());
                    }
                    Avm1Action::DefineFunction2(hdr) => {
                        if !hdr.name.is_empty() {
                            funcs.insert(hdr.name.as_str().to_owned());
                        }
                        body_hash.update(hdr.name.raw_bytes());
                    }
                    other => {
                        let _ = std::fmt::Write::write_fmt(
                            &mut HasherFmt(&mut body_hash),
                            format_args!("{:?}", std::mem::discriminant(other)),
                        );
                    }
                }
            }
        }
    }

    let called_v: Vec<String> = called.into_iter().take(64).collect();
    let reads_v: Vec<String> = reads.into_iter().take(64).collect();
    let writes_v: Vec<String> = writes.into_iter().take(64).collect();
    let nb_fp = hash_neighborhood(&called_v, &reads_v, &writes_v);

    CodeTargetAnchor {
        movie_anchor: build_movie_target_anchor(movie),
        member_kind: CodeMemberKind::As2Unit,
        class_qname: None,
        member_name: None,
        is_static: false,
        as2_kind: Some(as2_kind),
        owner_symbol: None,
        frame,
        action_or_cond_index: idx,
        depth,
        event_name,
        param_types: Vec::new(),
        return_or_value_type: None,
        min_args: None,
        has_rest: false,
        called_methods: called_v,
        read_properties: reads_v,
        written_properties: writes_v,
        neighborhood_fingerprint: nb_fp,
        string_literals: strs.into_iter().take(48).collect(),
        numeric_literals: nums.into_iter().take(48).collect(),
        declared_functions: funcs.into_iter().collect(),
        canonical_semantic_hash: body_hash.finalize().to_hex().to_string(),
    }
}

struct HasherFmt<'a>(&'a mut Hasher);
impl std::fmt::Write for HasherFmt<'_> {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        self.0.update(s.as_bytes());
        Ok(())
    }
}

fn decompose_as2_target(
    target: &As2Target,
) -> (
    As2UnitAnchorKind,
    Option<CharacterId>,
    Option<u16>,
    Option<u32>,
    Option<u16>,
    Option<String>,
) {
    match target {
        As2Target::RootFrameAction {
            frame,
            action_index,
        } => (
            As2UnitAnchorKind::RootFrameAction,
            None,
            Some(*frame),
            Some(*action_index),
            None,
            None,
        ),
        As2Target::RootClipEvent { depth, event } => (
            As2UnitAnchorKind::RootClipEvent,
            None,
            None,
            None,
            Some(*depth),
            Some(event.clone()),
        ),
        As2Target::SymbolInit { symbol } => (
            As2UnitAnchorKind::SymbolInit,
            Some(*symbol),
            None,
            None,
            None,
            None,
        ),
        As2Target::SymbolFrameAction {
            symbol,
            frame,
            action_index,
        } => (
            As2UnitAnchorKind::SymbolFrameAction,
            Some(*symbol),
            Some(*frame),
            Some(*action_index),
            None,
            None,
        ),
        As2Target::SymbolClipEvent {
            symbol,
            depth,
            event,
        } => (
            As2UnitAnchorKind::SymbolClipEvent,
            Some(*symbol),
            None,
            None,
            Some(*depth),
            Some(event.clone()),
        ),
        As2Target::ButtonCond { button, cond_index } => (
            As2UnitAnchorKind::ButtonCond,
            Some(*button),
            None,
            Some(*cond_index),
            None,
            None,
        ),
    }
}

/// Checks whether two AVM2 method bodies differ ONLY by scalar/string constant push values
/// (with identical signature, control flow, and non-literal instructions) and returns a list of
/// safe whole-method `old_value -> new_value` constant replacements.
fn try_extract_avm2_pure_const_replacements(
    base_abc: &AbcFileSnapshot,
    base_midx: u32,
    mod_abc: &AbcFileSnapshot,
    mod_midx: u32,
) -> Option<Vec<(ConstantValue, ConstantValue)>> {
    let bm = base_abc.methods.get(base_midx as usize)?;
    let mm = mod_abc.methods.get(mod_midx as usize)?;
    if bm.param_types.len() != mm.param_types.len()
        || format_multiname_qname(base_abc, bm.return_type)
            != format_multiname_qname(mod_abc, mm.return_type)
        || bm
            .param_types
            .iter()
            .zip(mm.param_types.iter())
            .any(|(&a, &b)| format_multiname_qname(base_abc, a) != format_multiname_qname(mod_abc, b))
        || bm.options.as_ref().map_or(0, Vec::len) != mm.options.as_ref().map_or(0, Vec::len)
    {
        return None;
    }
    if let (Some(bo), Some(mo)) = (&bm.options, &mm.options) {
        for (a, b) in bo.iter().zip(mo.iter()) {
            if pool_opt_const_val(base_abc, a.kind, a.val)
                != pool_opt_const_val(mod_abc, b.kind, b.val)
            {
                return None;
            }
        }
    }

    let (_, b_body) = base_abc.body_for_method(base_midx)?;
    let (_, m_body) = mod_abc.body_for_method(mod_midx)?;
    if !b_body.exceptions.is_empty() || !m_body.exceptions.is_empty() {
        return None;
    }
    let b_code = b_body.code_bytes(&base_abc.backing_bytes);
    let m_code = m_body.code_bytes(&mod_abc.backing_bytes);
    let b_dec = decode_instructions(b_code).ok()?;
    let m_dec = decode_instructions(m_code).ok()?;
    let b_reloc = RelocCode::from_decoded(&b_dec, b_code.len() as u32, &b_body.exceptions);
    let m_reloc = RelocCode::from_decoded(&m_dec, m_code.len() as u32, &m_body.exceptions);
    if b_reloc.instrs.len() != m_reloc.instrs.len() {
        return None;
    }

    let mut base_consts: Vec<ConstantValue> = Vec::new();
    let mut mod_consts: Vec<ConstantValue> = Vec::new();

    for (bi, mi) in b_reloc.instrs.iter().zip(m_reloc.instrs.iter()) {
        match (bi, mi) {
            (
                RelocInstr::Branch {
                    opcode: o1,
                    target: t1,
                },
                RelocInstr::Branch {
                    opcode: o2,
                    target: t2,
                },
            ) => {
                if o1 != o2 || t1 != t2 {
                    return None;
                }
            }
            (
                RelocInstr::LookupSwitch {
                    default_target: d1,
                    case_targets: c1,
                },
                RelocInstr::LookupSwitch {
                    default_target: d2,
                    case_targets: c2,
                },
            ) => {
                if d1 != d2 || c1 != c2 {
                    return None;
                }
            }
            (RelocInstr::Op(op1), RelocInstr::Op(op2)) => {
                match (
                    avm2_op_as_const_val(base_abc, op1),
                    avm2_op_as_const_val(mod_abc, op2),
                ) {
                    (Some(c1), Some(c2)) => {
                        base_consts.push(c1);
                        mod_consts.push(c2);
                    }
                    (None, None) => {
                        if !avm2_non_const_ops_semantically_eq(base_abc, op1, mod_abc, op2) {
                            return None;
                        }
                    }
                    _ => return None,
                }
            }
            _ => return None,
        }
    }

    // Check that every distinct changed `old_val` maps consistently to a single `new_val` across
    // the method (so `ConstantSelector::MatchValue { expected: old_val, occurrence: None }` is exact!).
    let mut mapping: Vec<(ConstantValue, ConstantValue)> = Vec::new();
    for (c_old, c_new) in base_consts.iter().zip(mod_consts.iter()) {
        if let Some((_, existing_target)) = mapping.iter().find(|(o, _)| o == c_old) {
            if existing_target != c_new {
                return None;
            }
        } else if c_old != c_new {
            // Ensure no earlier unchanged occurrence of `c_old` existed!
            if base_consts
                .iter()
                .zip(mod_consts.iter())
                .any(|(bo, mo)| bo == c_old && mo != c_new)
            {
                return None;
            }
            mapping.push((c_old.clone(), c_new.clone()));
        }
    }

    if mapping.is_empty() {
        return None;
    }
    // Avoid sequential chaining collisions (`A -> B` followed by `B -> C`)
    for (i, (_, new_v)) in mapping.iter().enumerate() {
        if mapping[i + 1..].iter().any(|(later_old, _)| later_old == new_v) {
            return None;
        }
    }
    Some(mapping)
}

fn avm2_op_as_const_val(abc: &AbcFileSnapshot, op: &Avm2Op) -> Option<ConstantValue> {
    match op {
        Avm2Op::PushByte(b) => Some(ConstantValue::Int(i32::from(*b))),
        Avm2Op::PushShort(s) => Some(ConstantValue::Int(i32::from(*s))),
        Avm2Op::PushInt(idx) if *idx != 0 => abc
            .cpool
            .get_int(*idx)
            .ok()
            .map(ConstantValue::Int),
        Avm2Op::PushUint(idx) if *idx != 0 => abc
            .cpool
            .get_uint(*idx)
            .ok()
            .map(ConstantValue::Uint),
        Avm2Op::PushDouble(idx) if *idx != 0 => abc
            .cpool
            .get_double_bits(*idx)
            .ok()
            .map(|b| ConstantValue::Number(f64::from_bits(b))),
        Avm2Op::PushString(idx) if *idx != 0 => abc
            .cpool
            .get_string(*idx)
            .ok()
            .flatten()
            .map(|s| ConstantValue::String(s.as_str().to_owned())),
        Avm2Op::PushTrue => Some(ConstantValue::Bool(true)),
        Avm2Op::PushFalse => Some(ConstantValue::Bool(false)),
        _ => None,
    }
}

fn avm2_non_const_ops_semantically_eq(
    abc1: &AbcFileSnapshot,
    op1: &Avm2Op,
    abc2: &AbcFileSnapshot,
    op2: &Avm2Op,
) -> bool {
    if op1.opcode_byte() != op2.opcode_byte() {
        return false;
    }
    match (op1, op2) {
        (Avm2Op::GetSuper(m1), Avm2Op::GetSuper(m2))
        | (Avm2Op::SetSuper(m1), Avm2Op::SetSuper(m2))
        | (Avm2Op::FindPropStrict(m1), Avm2Op::FindPropStrict(m2))
        | (Avm2Op::FindProperty(m1), Avm2Op::FindProperty(m2))
        | (Avm2Op::GetLex(m1), Avm2Op::GetLex(m2))
        | (Avm2Op::SetProperty(m1), Avm2Op::SetProperty(m2))
        | (Avm2Op::GetProperty(m1), Avm2Op::GetProperty(m2))
        | (Avm2Op::InitProperty(m1), Avm2Op::InitProperty(m2))
        | (Avm2Op::DeleteProperty(m1), Avm2Op::DeleteProperty(m2))
        | (Avm2Op::Coerce(m1), Avm2Op::Coerce(m2))
        | (Avm2Op::AsType(m1), Avm2Op::AsType(m2))
        | (Avm2Op::IsType(m1), Avm2Op::IsType(m2)) => {
            format_multiname_qname(abc1, *m1) == format_multiname_qname(abc2, *m2)
        }
        (
            Avm2Op::CallProperty {
                multiname: m1,
                arg_count: a1,
            },
            Avm2Op::CallProperty {
                multiname: m2,
                arg_count: a2,
            },
        )
        | (
            Avm2Op::CallPropVoid {
                multiname: m1,
                arg_count: a1,
            },
            Avm2Op::CallPropVoid {
                multiname: m2,
                arg_count: a2,
            },
        )
        | (
            Avm2Op::CallPropLex {
                multiname: m1,
                arg_count: a1,
            },
            Avm2Op::CallPropLex {
                multiname: m2,
                arg_count: a2,
            },
        )
        | (
            Avm2Op::CallSuper {
                multiname: m1,
                arg_count: a1,
            },
            Avm2Op::CallSuper {
                multiname: m2,
                arg_count: a2,
            },
        )
        | (
            Avm2Op::CallSuperVoid {
                multiname: m1,
                arg_count: a1,
            },
            Avm2Op::CallSuperVoid {
                multiname: m2,
                arg_count: a2,
            },
        )
        | (
            Avm2Op::ConstructProp {
                multiname: m1,
                arg_count: a1,
            },
            Avm2Op::ConstructProp {
                multiname: m2,
                arg_count: a2,
            },
        ) => a1 == a2 && format_multiname_qname(abc1, *m1) == format_multiname_qname(abc2, *m2),
        (Avm2Op::NewFunction(_), Avm2Op::NewFunction(_))
        | (Avm2Op::CallStatic { .. }, Avm2Op::CallStatic { .. }) => false,
        _ => op1 == op2,
    }
}

/// Strips raw constant-pool index anchors (`ns_anchor`, `mn_anchor`, `PropQualifier::NsId`/`MnId`)
/// from lifted `CompilationUnit`s so emitted recipe source never embeds `v1.0` pool `u30` indices.
fn scrub_as3_unit_pool_anchors(unit: &mut CompilationUnit) {
    for item in unit
        .package
        .items
        .iter_mut()
        .chain(unit.out_of_package_items.iter_mut())
    {
        match item {
            TopLevelDecl::Class(c) => {
                c.ns_anchor = None;
                if let Some(ref mut s) = c.super_name {
                    scrub_typeref(s);
                }
                for i in &mut c.interfaces {
                    scrub_typeref(i);
                }
                for m in &mut c.members {
                    match m {
                        ClassMember::Field(f) => {
                            f.ns_anchor = None;
                            scrub_typeref(&mut f.ty);
                            if let Some(ref mut ie) = f.init {
                                scrub_expr(ie);
                            }
                        }
                        ClassMember::Method(md) => scrub_as3_method_pool_anchors(md),
                        ClassMember::StaticInit(stmts) => scrub_stmts(stmts),
                        ClassMember::Namespace(n) => {
                            n.ns_anchor = None;
                        }
                        ClassMember::UseNamespace(_) => {}
                    }
                }
            }
            TopLevelDecl::Interface(ifc) => {
                ifc.ns_anchor = None;
                for e in &mut ifc.extends {
                    scrub_typeref(e);
                }
                for m in &mut ifc.members {
                    if let ClassMember::Method(md) = m {
                        scrub_as3_method_pool_anchors(md);
                    }
                }
            }
            TopLevelDecl::Function(md) => scrub_as3_method_pool_anchors(md),
            TopLevelDecl::Var(f) => {
                f.ns_anchor = None;
                scrub_typeref(&mut f.ty);
                if let Some(ref mut ie) = f.init {
                    scrub_expr(ie);
                }
            }
            TopLevelDecl::Namespace(n) => {
                n.ns_anchor = None;
            }
            TopLevelDecl::ScriptInit(stmts) => scrub_stmts(stmts),
        }
    }
}

fn scrub_as3_method_pool_anchors(md: &mut MethodDecl) {
    md.ns_anchor = None;
    for p in &mut md.params {
        scrub_typeref(&mut p.ty);
    }
    scrub_typeref(&mut md.return_type);
    if let Some(ref mut body) = md.body {
        scrub_stmts(body);
    }
}

fn rewrite_bridge_calls_to_orig_alias(stmts: &mut [Stmt], bridge_name: &str, alias: &str) {
    for st in stmts {
        match st {
            Stmt::Block(b) => rewrite_bridge_calls_to_orig_alias(b, bridge_name, alias),
            Stmt::VarDecl { decls, .. } => {
                for d in decls {
                    if let Some(ref mut ie) = d.init {
                        rewrite_bridge_expr_to_orig_alias(ie, bridge_name, alias);
                    }
                }
            }
            Stmt::Expr(e)
            | Stmt::Return(Some(e))
            | Stmt::Throw(e)
            | Stmt::DefaultXmlNamespace(e) => {
                rewrite_bridge_expr_to_orig_alias(e, bridge_name, alias);
            }
            Stmt::If {
                cond,
                then_branch,
                else_branch,
            } => {
                rewrite_bridge_expr_to_orig_alias(cond, bridge_name, alias);
                rewrite_bridge_calls_to_orig_alias(then_branch, bridge_name, alias);
                if let Some(eb) = else_branch {
                    rewrite_bridge_calls_to_orig_alias(eb, bridge_name, alias);
                }
            }
            Stmt::While { cond, body, .. } | Stmt::DoWhile { cond, body, .. } => {
                rewrite_bridge_expr_to_orig_alias(cond, bridge_name, alias);
                rewrite_bridge_calls_to_orig_alias(body, bridge_name, alias);
            }
            Stmt::For {
                init,
                cond,
                update,
                body,
                ..
            } => {
                if let Some(i) = init {
                    rewrite_bridge_calls_to_orig_alias(
                        std::slice::from_mut(i.as_mut()),
                        bridge_name,
                        alias,
                    );
                }
                if let Some(c) = cond {
                    rewrite_bridge_expr_to_orig_alias(c, bridge_name, alias);
                }
                if let Some(u) = update {
                    rewrite_bridge_expr_to_orig_alias(u, bridge_name, alias);
                }
                rewrite_bridge_calls_to_orig_alias(body, bridge_name, alias);
            }
            Stmt::ForIn {
                binding,
                object,
                body,
                ..
            } => {
                if let afdec_avm2::ForInBinding::Target(e) = binding {
                    rewrite_bridge_expr_to_orig_alias(e, bridge_name, alias);
                }
                rewrite_bridge_expr_to_orig_alias(object, bridge_name, alias);
                rewrite_bridge_calls_to_orig_alias(body, bridge_name, alias);
            }
            Stmt::Switch { expr, cases, .. } => {
                rewrite_bridge_expr_to_orig_alias(expr, bridge_name, alias);
                for c in cases {
                    for l in c.labels.iter_mut().flatten() {
                        rewrite_bridge_expr_to_orig_alias(l, bridge_name, alias);
                    }
                    rewrite_bridge_calls_to_orig_alias(&mut c.stmts, bridge_name, alias);
                }
            }
            Stmt::Try {
                try_body,
                catches,
                finally_body,
            } => {
                rewrite_bridge_calls_to_orig_alias(try_body, bridge_name, alias);
                for c in catches {
                    rewrite_bridge_calls_to_orig_alias(&mut c.body, bridge_name, alias);
                }
                if let Some(fb) = finally_body {
                    rewrite_bridge_calls_to_orig_alias(fb, bridge_name, alias);
                }
            }
            Stmt::With { object, body } => {
                rewrite_bridge_expr_to_orig_alias(object, bridge_name, alias);
                rewrite_bridge_calls_to_orig_alias(body, bridge_name, alias);
            }
            Stmt::Labeled { stmt, .. } => {
                rewrite_bridge_calls_to_orig_alias(
                    std::slice::from_mut(stmt.as_mut()),
                    bridge_name,
                    alias,
                );
            }
            _ => {}
        }
    }
}

fn rewrite_bridge_expr_to_orig_alias(expr: &mut Expr, bridge_name: &str, alias: &str) {
    let matches_bridge = match expr {
        Expr::Member {
            prop: PropName::Ident { name, .. },
            ..
        } => name.as_str() == bridge_name,
        Expr::Lexical(PropName::Ident { name, .. }) => name.as_str() == bridge_name,
        Expr::Local(id) => id.as_str() == bridge_name,
        _ => false,
    };
    if matches_bridge {
        *expr = Expr::Local(afdec_avm2::Ident::synthetic(alias));
        return;
    }
    match expr {
        Expr::Member { object, prop } | Expr::Descendants { object, prop } => {
            rewrite_bridge_expr_to_orig_alias(object, bridge_name, alias);
            if let PropName::Computed { expr: pe, .. } = prop {
                rewrite_bridge_expr_to_orig_alias(pe, bridge_name, alias);
            }
        }
        Expr::Call { callee, args } | Expr::New { callee, args } => {
            rewrite_bridge_expr_to_orig_alias(callee, bridge_name, alias);
            for a in args {
                rewrite_bridge_expr_to_orig_alias(a, bridge_name, alias);
            }
        }
        Expr::SuperMethodCall { args, .. }
        | Expr::ArrayLit(args)
        | Expr::SuperCall(args)
        | Expr::Comma(args)
        | Expr::Intrinsic { args, .. } => {
            for a in args {
                rewrite_bridge_expr_to_orig_alias(a, bridge_name, alias);
            }
        }
        Expr::VectorLit { elems, .. } => {
            for e in elems {
                rewrite_bridge_expr_to_orig_alias(e, bridge_name, alias);
            }
        }
        Expr::ObjectLit(entries) => {
            for (k, v) in entries {
                if let afdec_avm2::ObjectKey::Computed(ke) = k {
                    rewrite_bridge_expr_to_orig_alias(ke, bridge_name, alias);
                }
                rewrite_bridge_expr_to_orig_alias(v, bridge_name, alias);
            }
        }
        Expr::Function(c) => rewrite_bridge_calls_to_orig_alias(&mut c.body, bridge_name, alias),
        Expr::ApplyType { base, .. }
        | Expr::Unary { expr: base, .. }
        | Expr::Delete(base)
        | Expr::IsType { expr: base, .. }
        | Expr::AsType { expr: base, .. }
        | Expr::Coerce { expr: base, .. } => {
            rewrite_bridge_expr_to_orig_alias(base, bridge_name, alias);
        }
        Expr::Binary { lhs, rhs, .. }
        | Expr::IsLate { lhs, rhs }
        | Expr::AsLate { lhs, rhs }
        | Expr::Assign {
            target: lhs,
            value: rhs,
            ..
        } => {
            rewrite_bridge_expr_to_orig_alias(lhs, bridge_name, alias);
            rewrite_bridge_expr_to_orig_alias(rhs, bridge_name, alias);
        }
        Expr::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            rewrite_bridge_expr_to_orig_alias(cond, bridge_name, alias);
            rewrite_bridge_expr_to_orig_alias(then_expr, bridge_name, alias);
            rewrite_bridge_expr_to_orig_alias(else_expr, bridge_name, alias);
        }
        _ => {}
    }
}

fn scrub_typeref(ty: &mut TypeRef) {
    match ty {
        TypeRef::Named {
            ns_anchor,
            mn_anchor,
            ..
        } => {
            *ns_anchor = None;
            *mn_anchor = None;
        }
        TypeRef::Parameterized { base, params } => {
            scrub_typeref(base);
            for p in params {
                scrub_typeref(p);
            }
        }
        TypeRef::Any | TypeRef::Void => {}
    }
}

fn scrub_prop_name(p: &mut PropName) {
    match p {
        PropName::Ident { ns, .. } => {
            if matches!(ns, PropQualifier::NsId(_) | PropQualifier::MnId(_)) {
                *ns = PropQualifier::None;
            } else if let PropQualifier::Rtqname(ref mut e) = ns {
                scrub_expr(e);
            }
        }
        PropName::Computed { ns, expr, .. } => {
            if matches!(ns, PropQualifier::NsId(_) | PropQualifier::MnId(_)) {
                *ns = PropQualifier::None;
            } else if let PropQualifier::Rtqname(ref mut e) = ns {
                scrub_expr(e);
            }
            scrub_expr(expr);
        }
    }
}

fn scrub_stmts(stmts: &mut [Stmt]) {
    for st in stmts {
        match st {
            Stmt::Block(b) => scrub_stmts(b),
            Stmt::VarDecl { decls, .. } => {
                for d in decls {
                    scrub_typeref(&mut d.ty);
                    if let Some(ref mut ie) = d.init {
                        scrub_expr(ie);
                    }
                }
            }
            Stmt::Expr(e) | Stmt::Return(Some(e)) | Stmt::Throw(e) | Stmt::DefaultXmlNamespace(e) => {
                scrub_expr(e);
            }
            Stmt::If {
                cond,
                then_branch,
                else_branch,
            } => {
                scrub_expr(cond);
                scrub_stmts(then_branch);
                if let Some(eb) = else_branch {
                    scrub_stmts(eb);
                }
            }
            Stmt::While { cond, body, .. } | Stmt::DoWhile { cond, body, .. } => {
                scrub_expr(cond);
                scrub_stmts(body);
            }
            Stmt::For {
                init,
                cond,
                update,
                body,
                ..
            } => {
                if let Some(i) = init {
                    scrub_stmts(std::slice::from_mut(i.as_mut()));
                }
                if let Some(c) = cond {
                    scrub_expr(c);
                }
                if let Some(u) = update {
                    scrub_expr(u);
                }
                scrub_stmts(body);
            }
            Stmt::ForIn {
                binding,
                object,
                body,
                ..
            } => {
                match binding {
                    afdec_avm2::ForInBinding::Var { ty, .. } => scrub_typeref(ty),
                    afdec_avm2::ForInBinding::Target(e) => scrub_expr(e),
                }
                scrub_expr(object);
                scrub_stmts(body);
            }
            Stmt::Switch { expr, cases, .. } => {
                scrub_expr(expr);
                for c in cases {
                    for l in c.labels.iter_mut().flatten() {
                        scrub_expr(l);
                    }
                    scrub_stmts(&mut c.stmts);
                }
            }
            Stmt::Try {
                try_body,
                catches,
                finally_body,
            } => {
                scrub_stmts(try_body);
                for c in catches {
                    scrub_typeref(&mut c.ty);
                    scrub_stmts(&mut c.body);
                }
                if let Some(fb) = finally_body {
                    scrub_stmts(fb);
                }
            }
            Stmt::With { object, body } => {
                scrub_expr(object);
                scrub_stmts(body);
            }
            Stmt::Labeled { stmt, .. } => scrub_stmts(std::slice::from_mut(stmt.as_mut())),
            _ => {}
        }
    }
}

fn scrub_expr(expr: &mut Expr) {
    match expr {
        Expr::Lexical(p) | Expr::SuperMember(p) => scrub_prop_name(p),
        Expr::Member { object, prop } | Expr::Descendants { object, prop } => {
            scrub_expr(object);
            scrub_prop_name(prop);
        }
        Expr::ArrayLit(es)
        | Expr::SuperCall(es)
        | Expr::Comma(es)
        | Expr::Intrinsic { args: es, .. } => {
            for e in es {
                scrub_expr(e);
            }
        }
        Expr::VectorLit { elem_ty, elems } => {
            scrub_typeref(elem_ty);
            for e in elems {
                scrub_expr(e);
            }
        }
        Expr::ObjectLit(entries) => {
            for (k, v) in entries {
                if let afdec_avm2::ObjectKey::Computed(ke) = k {
                    scrub_expr(ke);
                }
                scrub_expr(v);
            }
        }
        Expr::Function(c) => {
            for p in &mut c.params {
                scrub_typeref(&mut p.ty);
            }
            scrub_typeref(&mut c.return_type);
            scrub_stmts(&mut c.body);
        }
        Expr::Call { callee, args } | Expr::New { callee, args } => {
            scrub_expr(callee);
            for a in args {
                scrub_expr(a);
            }
        }
        Expr::SuperMethodCall { prop, args } => {
            scrub_prop_name(prop);
            for a in args {
                scrub_expr(a);
            }
        }
        Expr::ApplyType { base, params } => {
            scrub_expr(base);
            for p in params {
                scrub_typeref(p);
            }
        }
        Expr::Unary { expr: e, .. } | Expr::Delete(e) => scrub_expr(e),
        Expr::IsType { expr: e, ty }
        | Expr::AsType { expr: e, ty }
        | Expr::Coerce { expr: e, ty } => {
            scrub_expr(e);
            scrub_typeref(ty);
        }
        Expr::Binary { lhs, rhs, .. }
        | Expr::IsLate { lhs, rhs }
        | Expr::AsLate { lhs, rhs }
        | Expr::Assign {
            target: lhs,
            value: rhs,
            ..
        } => {
            scrub_expr(lhs);
            scrub_expr(rhs);
        }
        Expr::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            scrub_expr(cond);
            scrub_expr(then_expr);
            scrub_expr(else_expr);
        }
        _ => {}
    }
}

/// Prints a single `ClassMember` using an import-free standalone context so every qualified type
/// (`flash.utils.ByteArray`, etc.) prints with its full dotted package path.
fn print_standalone_as3_class_member(
    cls_decl: &afdec_avm2::ClassDecl,
    key: &As3MemberKey,
) -> Option<String> {
    let empty_unit = CompilationUnit {
        package: PackageDecl {
            name: None,
            imports: Vec::new(),
            use_namespaces: Vec::new(),
            items: Vec::new(),
            span: Default::default(),
        },
        out_of_package_imports: Vec::new(),
        out_of_package_use_namespaces: Vec::new(),
        out_of_package_items: Vec::new(),
    };
    for m in &cls_decl.members {
        match m {
            ClassMember::Field(f)
                if key.kind == As3TraitKeyKind::SlotOrConst
                    && f.is_static == key.is_static
                    && f.name.as_str() == key.name =>
            {
                return Some(
                    afdec_avm2::printer::print_class_member_in_unit(&empty_unit, m)
                        .trim()
                        .to_owned(),
                );
            }
            ClassMember::Method(md) if md.is_static == key.is_static && md.name.as_str() == key.name => {
                let kind_ok = matches!(
                    (&key.kind, md.kind),
                    (As3TraitKeyKind::Method, MethodKind::Normal)
                        | (As3TraitKeyKind::Getter, MethodKind::Getter)
                        | (As3TraitKeyKind::Setter, MethodKind::Setter)
                );
                if kind_ok {
                    return Some(print_method_decl(md).trim().to_owned());
                }
            }
            _ => {}
        }
    }
    None
}

/// Builds an optional `${param_name}` template source when `params` contains `"new_*"` (or named
/// parameters) matching changed scalar tokens in `mod_src`.
fn build_parameterized_source(
    base_src: Option<&str>,
    mod_src: &str,
    params: &BTreeMap<String, RecipeParamValue>,
) -> Option<String> {
    if params.is_empty() {
        return None;
    }
    let mut tmpl = mod_src.to_owned();
    let mut changed_any = false;

    for (key, val) in params {
        if key.starts_with("old_") {
            continue;
        }
        if let Some(num) = val.as_i64() {
            let num_tok = num.to_string();
            // Only parameterize tokens that actually changed from `base_src` (or if `base_src` had fewer occurrences)
            let base_occ = base_src.map_or(0, |b| count_numeric_token(b, &num_tok));
            let mod_occ = count_numeric_token(&tmpl, &num_tok);
            if mod_occ > base_occ {
                if base_occ == 0 {
                    tmpl = replace_numeric_token(&tmpl, &num_tok, &format!("${{{key}}}"));
                    changed_any = true;
                } else {
                    // Replace only occurrences that align with `old_*` or added positions
                    tmpl = replace_numeric_token(&tmpl, &num_tok, &format!("${{{key}}}"));
                    changed_any = true;
                }
            }
        }
    }

    changed_any.then_some(tmpl)
}

fn resolve_code_source(
    default_source: &str,
    parameterized_source: Option<&str>,
    params: &BTreeMap<String, RecipeParamValue>,
) -> String {
    let mut src = match parameterized_source {
        Some(t) if !params.is_empty() => t.to_owned(),
        _ => default_source.to_owned(),
    };
    for (k, v) in params {
        let placeholder = format!("${{{k}}}");
        if src.contains(&placeholder) {
            src = src.replace(&placeholder, &v.to_source_literal());
        }
    }
    src
}

fn match_const_params(
    old_val: &ConstantValue,
    new_val: &ConstantValue,
    params: &BTreeMap<String, RecipeParamValue>,
) -> (Option<String>, Option<String>) {
    let mut exp_p = None;
    let mut new_p = None;
    for (k, v) in params {
        if exp_p.is_none() && (k.starts_with("old_") || !k.starts_with("new_")) {
            if const_matches_param(old_val, v) && !k.starts_with("new_") {
                exp_p = Some(k.clone());
            }
        }
        if new_p.is_none() && (k.starts_with("new_") || !k.starts_with("old_")) {
            if const_matches_param(new_val, v) && !k.starts_with("old_") {
                new_p = Some(k.clone());
            }
        }
    }
    (exp_p, new_p)
}

fn const_matches_param(cv: &ConstantValue, pv: &RecipeParamValue) -> bool {
    match (cv, pv) {
        (ConstantValue::Int(a), RecipeParamValue::Int(b)) => i64::from(*a) == *b,
        (ConstantValue::Uint(a), RecipeParamValue::Int(b)) => i64::from(*a) == *b,
        (ConstantValue::Number(a), RecipeParamValue::Float(b)) => (a - b).abs() <= 1e-9,
        (ConstantValue::Number(a), RecipeParamValue::Int(b)) => (*a - (*b as f64)).abs() <= 1e-9,
        (ConstantValue::Bool(a), RecipeParamValue::Bool(b)) => a == b,
        (ConstantValue::String(a), RecipeParamValue::String(b)) => a == b,
        _ => false,
    }
}

fn count_numeric_token(src: &str, tok: &str) -> usize {
    let bytes = src.as_bytes();
    let tbytes = tok.as_bytes();
    if tbytes.is_empty() || bytes.len() < tbytes.len() {
        return 0;
    }
    let mut count = 0usize;
    let mut i = 0usize;
    while i + tbytes.len() <= bytes.len() {
        if &bytes[i..i + tbytes.len()] == tbytes
            && is_num_token_boundary_before(bytes, i)
            && is_num_token_boundary_after(bytes, i + tbytes.len())
        {
            count += 1;
            i += tbytes.len();
        } else {
            i += 1;
        }
    }
    count
}

fn replace_numeric_token(src: &str, tok: &str, replacement: &str) -> String {
    let bytes = src.as_bytes();
    let tbytes = tok.as_bytes();
    if tbytes.is_empty() || bytes.len() < tbytes.len() {
        return src.to_owned();
    }
    let mut out = String::with_capacity(src.len() + 16);
    let mut last_copied = 0usize;
    let mut i = 0usize;
    let mut in_str: Option<u8> = None;

    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = in_str {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == q {
                in_str = None;
            }
            i += 1;
            continue;
        }
        if b == b'"' || b == b'\'' {
            in_str = Some(b);
            i += 1;
            continue;
        }
        if i + tbytes.len() <= bytes.len()
            && &bytes[i..i + tbytes.len()] == tbytes
            && is_num_token_boundary_before(bytes, i)
            && is_num_token_boundary_after(bytes, i + tbytes.len())
        {
            out.push_str(&src[last_copied..i]);
            out.push_str(replacement);
            i += tbytes.len();
            last_copied = i;
            continue;
        }
        i += 1;
    }
    out.push_str(&src[last_copied..]);
    out
}

fn is_num_token_boundary_before(bytes: &[u8], pos: usize) -> bool {
    if pos == 0 {
        return true;
    }
    let prev = bytes[pos - 1];
    !(prev.is_ascii_alphanumeric() || prev == b'_' || prev == b'$' || prev == b'.' || prev == b'#')
}

fn is_num_token_boundary_after(bytes: &[u8], end: usize) -> bool {
    if end >= bytes.len() {
        return true;
    }
    let next = bytes[end];
    !(next.is_ascii_alphanumeric() || next == b'_' || next == b'$' || next == b'.')
}

fn replace_identifier_token(src: &str, ident: &str, replacement: &str) -> String {
    let bytes = src.as_bytes();
    let ibytes = ident.as_bytes();
    if ibytes.is_empty() || bytes.len() < ibytes.len() {
        return src.to_owned();
    }
    let is_id = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b == b'$';
    let mut out = String::with_capacity(src.len());
    let mut last = 0usize;
    let mut i = 0usize;
    while i + ibytes.len() <= bytes.len() {
        if &bytes[i..i + ibytes.len()] == ibytes
            && (i == 0 || !is_id(bytes[i - 1]))
            && (i + ibytes.len() == bytes.len() || !is_id(bytes[i + ibytes.len()]))
        {
            out.push_str(&src[last..i]);
            out.push_str(replacement);
            i += ibytes.len();
            last = i;
        } else {
            i += 1;
        }
    }
    out.push_str(&src[last..]);
    out
}

fn merge_parameters(
    defaults: &BTreeMap<String, RecipeParamValue>,
    overrides: &BTreeMap<String, RecipeParamValue>,
) -> BTreeMap<String, RecipeParamValue> {
    let mut merged = defaults.clone();
    for (k, v) in overrides {
        merged.insert(k.clone(), v.clone());
    }
    merged
}

// ============================================================================
// Low-Level ABC, Bitmap/Binary, Tag & Similarity Utilities
// ============================================================================

fn index_as3_class_traits(abc: &AbcFileSnapshot, cidx: usize) -> BTreeMap<As3MemberKey, TraitInfo> {
    let mut map = BTreeMap::new();
    let inst = &abc.instances[cidx];
    let cls = &abc.classes[cidx];
    for (is_static, traits) in [(false, &inst.traits), (true, &cls.traits)] {
        for tr in traits {
            let kind = match tr.data {
                TraitData::Method { .. } | TraitData::Function { .. } => As3TraitKeyKind::Method,
                TraitData::Getter { .. } => As3TraitKeyKind::Getter,
                TraitData::Setter { .. } => As3TraitKeyKind::Setter,
                TraitData::Slot { .. } | TraitData::Const { .. } => As3TraitKeyKind::SlotOrConst,
                TraitData::Class { .. } => continue,
            };
            let (_, lname, _) = extract_qname_parts(abc, tr.name);
            map.insert(
                As3MemberKey {
                    is_static,
                    kind,
                    name: lname.as_str().to_owned(),
                },
                tr.clone(),
            );
        }
    }
    map
}

fn as3_class_header_changed(
    base_abc: &AbcFileSnapshot,
    base_ci: usize,
    mod_abc: &AbcFileSnapshot,
    mod_ci: usize,
) -> bool {
    let bi = &base_abc.instances[base_ci];
    let mi = &mod_abc.instances[mod_ci];
    if bi.flags.0 != mi.flags.0 || bi.interfaces.len() != mi.interfaces.len() {
        return true;
    }
    if format_multiname_qname(base_abc, bi.super_name)
        != format_multiname_qname(mod_abc, mi.super_name)
    {
        return true;
    }
    for (&a, &b) in bi.interfaces.iter().zip(mi.interfaces.iter()) {
        if format_multiname_qname(base_abc, a) != format_multiname_qname(mod_abc, b) {
            return true;
        }
    }
    // Also fall back to whole-class recompilation if an existing Slot/Const changed its type,
    // mutability (`var` <-> `const`), or default-initializer presence (`None` <-> `Some`).
    let base_members = index_as3_class_traits(base_abc, base_ci);
    let mod_members = index_as3_class_traits(mod_abc, mod_ci);
    for (mkey, mtr) in &mod_members {
        if mkey.kind != As3TraitKeyKind::SlotOrConst {
            continue;
        }
        if let Some(btr) = base_members.get(mkey) {
            let b_is_const = matches!(btr.data, TraitData::Const { .. });
            let m_is_const = matches!(mtr.data, TraitData::Const { .. });
            if b_is_const != m_is_const {
                return true;
            }
            if format_multiname_qname(base_abc, trait_type_mn(btr))
                != format_multiname_qname(mod_abc, trait_type_mn(mtr))
            {
                return true;
            }
            let b_c = extract_trait_const_value(base_abc, btr);
            let m_c = extract_trait_const_value(mod_abc, mtr);
            if b_c != m_c && (b_c.is_none() || m_c.is_none()) {
                return true;
            }
        }
    }
    false
}

fn verify_as3_slot_expected_const(
    ws: &WorkspaceGraph,
    uri: &AfdecUri,
    expected: &ConstantValue,
) -> Result<(), AuthorError> {
    let afdec_core::EntityTarget::As3 {
        class_name,
        member: Some(anchor),
    } = &uri.entity
    else {
        return Ok(());
    };
    let movie = ws.movie_by_alias(&uri.movie)?;
    if movie.resolve_as3_method(class_name, Some(anchor)).is_some() {
        return Ok(());
    }
    let Some((abc_idx, cidx)) = movie.find_as3_class(class_name) else {
        return Ok(());
    };
    let (member_name, _) = MovieSnapshot::parse_member_anchor(anchor);
    let abc = &movie.abcs[abc_idx];
    for tr in abc.instances[cidx]
        .traits
        .iter()
        .chain(abc.classes[cidx].traits.iter())
    {
        let (_, lname, _) = extract_qname_parts(abc, tr.name);
        if lname.as_str() == member_name {
            if let Some(cur) = extract_trait_const_value(abc, tr) {
                if !const_values_approx_eq(&cur, expected) {
                    return Err(AuthorError::InvalidSpec(format!(
                        "PatchConstant expected `{expected:?}` on `{uri}`, but target has `{cur:?}`"
                    )));
                }
            }
            break;
        }
    }
    Ok(())
}

fn const_values_approx_eq(a: &ConstantValue, b: &ConstantValue) -> bool {
    match (a, b) {
        (ConstantValue::Int(x), ConstantValue::Int(y)) => x == y,
        (ConstantValue::Uint(x), ConstantValue::Uint(y)) => x == y,
        (ConstantValue::Int(x), ConstantValue::Uint(y))
        | (ConstantValue::Uint(y), ConstantValue::Int(x)) => i64::from(*x) == i64::from(*y),
        (ConstantValue::Number(x), ConstantValue::Number(y)) => (x - y).abs() <= 1e-9,
        (ConstantValue::Number(x), ConstantValue::Int(y))
        | (ConstantValue::Int(y), ConstantValue::Number(x)) => (*x - f64::from(*y)).abs() <= 1e-9,
        (ConstantValue::String(x), ConstantValue::String(y)) => x == y,
        (ConstantValue::Bool(x), ConstantValue::Bool(y)) => x == y,
        _ => false,
    }
}

fn trait_method_idx(tr: &TraitInfo) -> Option<u32> {
    match tr.data {
        TraitData::Method { method, .. }
        | TraitData::Getter { method, .. }
        | TraitData::Setter { method, .. } => Some(method),
        TraitData::Function { function, .. } => Some(function),
        _ => None,
    }
}

fn trait_type_mn(tr: &TraitInfo) -> u32 {
    match tr.data {
        TraitData::Slot { type_name, .. } | TraitData::Const { type_name, .. } => type_name,
        _ => 0,
    }
}

fn extract_trait_const_value(abc: &AbcFileSnapshot, tr: &TraitInfo) -> Option<ConstantValue> {
    let (TraitData::Slot {
        vindex,
        vkind: Some(vk),
        ..
    }
    | TraitData::Const {
        vindex,
        vkind: Some(vk),
        ..
    }) = tr.data
    else {
        return None;
    };
    pool_opt_const_val(abc, vk, vindex)
}

fn pool_opt_const_val(
    abc: &AbcFileSnapshot,
    vk: ConstantKind,
    vindex: u32,
) -> Option<ConstantValue> {
    match vk {
        ConstantKind::True => Some(ConstantValue::Bool(true)),
        ConstantKind::False => Some(ConstantValue::Bool(false)),
        ConstantKind::Int if vindex != 0 => abc
            .cpool
            .get_int(vindex)
            .ok()
            .map(ConstantValue::Int),
        ConstantKind::Uint if vindex != 0 => abc
            .cpool
            .get_uint(vindex)
            .ok()
            .map(ConstantValue::Uint),
        ConstantKind::Double if vindex != 0 => abc
            .cpool
            .get_double_bits(vindex)
            .ok()
            .map(|b| ConstantValue::Number(f64::from_bits(b))),
        ConstantKind::Utf8 if vindex != 0 => abc
            .cpool
            .get_string(vindex)
            .ok()
            .flatten()
            .map(|s| ConstantValue::String(s.as_str().to_owned())),
        _ => None,
    }
}

fn record_const_val_literal(
    cv: &ConstantValue,
    strs: &mut BTreeSet<String>,
    nums: &mut BTreeSet<i64>,
) {
    match cv {
        ConstantValue::Int(v) => {
            nums.insert(i64::from(*v));
        }
        ConstantValue::Uint(v) => {
            nums.insert(i64::from(*v));
        }
        ConstantValue::Number(f) => {
            if f.is_finite()
                && f.fract() == 0.0
                && (i64::MIN as f64..=i64::MAX as f64).contains(f)
            {
                nums.insert(*f as i64);
            }
        }
        ConstantValue::String(s) => {
            if !s.is_empty() {
                strs.insert(s.clone());
            }
        }
        ConstantValue::Bool(_) => {}
    }
}

fn format_multiname_qname(abc: &AbcFileSnapshot, mn_idx: u32) -> String {
    if mn_idx == 0 {
        return "*".to_owned();
    }
    let Some(mn) = abc.cpool.get_multiname(mn_idx).ok().flatten() else {
        return "*".to_owned();
    };
    match mn {
        MultinameInfo::QName { ns, name } | MultinameInfo::QNameA { ns, name } => {
            let lname = abc
                .cpool
                .get_string(*name)
                .ok()
                .flatten()
                .map(|s| s.as_str())
                .unwrap_or("*");
            let ns_opt = abc.cpool.get_namespace(*ns).ok().flatten();
            if ns_opt.is_some_and(|n| n.kind == NamespaceKind::PrivateNs) {
                return lname.to_owned();
            }
            let uri = ns_opt
                .and_then(|n| abc.cpool.get_string(n.name).ok().flatten())
                .map(|s| s.as_str())
                .unwrap_or("");
            if uri.is_empty() {
                lname.to_owned()
            } else {
                format!("{uri}.{lname}")
            }
        }
        MultinameInfo::Multiname { name, .. }
        | MultinameInfo::MultinameA { name, .. }
        | MultinameInfo::RTQName { name }
        | MultinameInfo::RTQNameA { name } => abc
            .cpool
            .get_string(*name)
            .ok()
            .flatten()
            .map(|s| s.as_str().to_owned())
            .unwrap_or_else(|| "*".to_owned()),
        MultinameInfo::TypeName { qname, params } => {
            let base = format_multiname_qname(abc, *qname);
            let ps: Vec<String> = params
                .iter()
                .map(|&p| format_multiname_qname(abc, p))
                .collect();
            format!("{base}.<{}>", ps.join(","))
        }
        _ => "*".to_owned(),
    }
}

fn multiname_local_str(abc: &AbcFileSnapshot, mn_idx: u32) -> Option<String> {
    let mn = abc.cpool.get_multiname(mn_idx).ok().flatten()?;
    let sidx = match mn {
        MultinameInfo::QName { name, .. }
        | MultinameInfo::QNameA { name, .. }
        | MultinameInfo::Multiname { name, .. }
        | MultinameInfo::MultinameA { name, .. }
        | MultinameInfo::RTQName { name }
        | MultinameInfo::RTQNameA { name } => *name,
        _ => return None,
    };
    abc.cpool
        .get_string(sidx)
        .ok()
        .flatten()
        .filter(|s| !s.is_empty())
        .map(|s| s.as_str().to_owned())
}

fn hash_neighborhood(called: &[String], reads: &[String], writes: &[String]) -> String {
    let mut h = Hasher::new();
    h.update(b"afdec.recipe.nb.v1:");
    let _ = serde_json::to_writer(&mut h, &(called, reads, writes));
    h.finalize().to_hex().to_string()
}

fn containment_recall<T: Ord>(expected_subset: &[T], candidate: &[T]) -> f64 {
    if expected_subset.is_empty() {
        return 1.0;
    }
    let sa: BTreeSet<&T> = expected_subset.iter().collect();
    let sb: BTreeSet<&T> = candidate.iter().collect();
    let inter = sa.intersection(&sb).count();
    inter as f64 / sa.len() as f64
}

fn jaccard_slice<T: Ord>(a: &[T], b: &[T]) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    let sa: BTreeSet<&T> = a.iter().collect();
    let sb: BTreeSet<&T> = b.iter().collect();
    let inter = sa.intersection(&sb).count();
    let union = sa.union(&sb).count();
    if union == 0 {
        1.0
    } else {
        inter as f64 / union as f64
    }
}

fn multiset_similarity(a: &[(SymbolKind, usize)], b: &[(SymbolKind, usize)]) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    let mut keys = BTreeSet::new();
    let ma: BTreeMap<SymbolKind, usize> = a.iter().copied().collect();
    let mb: BTreeMap<SymbolKind, usize> = b.iter().copied().collect();
    keys.extend(ma.keys().copied());
    keys.extend(mb.keys().copied());
    let mut inter = 0usize;
    let mut union = 0usize;
    for k in keys {
        let ca = ma.get(&k).copied().unwrap_or(0);
        let cb = mb.get(&k).copied().unwrap_or(0);
        inter += ca.min(cb);
        union += ca.max(cb);
    }
    if union == 0 {
        1.0
    } else {
        inter as f64 / union as f64
    }
}

fn rect_px_similarity(a: RectPx, b: RectPx) -> f64 {
    let dw = (a.w - b.w).abs();
    let dh = (a.h - b.h).abs();
    let dx = (a.x - b.x).abs();
    let dy = (a.y - b.y).abs();
    let scale = a.w.abs().max(a.h.abs()).max(b.w.abs()).max(b.h.abs()).max(1.0);
    let err = (dw + dh + 0.5 * (dx + dy)) / (2.5 * scale);
    (1.0 - f64::from(err)).clamp(0.0, 1.0)
}

fn find_symbol_anchor(entries: &[LogicalSymbolEntry], lid: &str) -> Option<SymbolTargetAnchor> {
    entries
        .iter()
        .find(|e| e.logical_id == lid)
        .map(|e| e.anchor.clone())
}

fn sanitize_id_fragment(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect()
}

fn extract_binary_payload(
    movie: &MovieSnapshot,
    cid: CharacterId,
) -> Result<(u32, String), AuthorError> {
    let ent = movie.symbols.get(&cid).ok_or_else(|| {
        AuthorError::InvalidSpec(format!("missing binary symbol CharacterId({})", cid.0))
    })?;
    let slot = &movie.container.tags[ent.tag_index];
    let raw = movie.container.raw.as_slice();
    if let TagPayload::Parsed(ref typed) = slot.payload {
        if let TypedTag::DefineBinaryData(ref bd) = **typed {
            return Ok((bd.reserved, base64_encode(bd.data.as_slice(raw))));
        }
    }
    Err(AuthorError::InvalidSpec(format!(
        "CharacterId({}) is not a DefineBinaryData tag",
        cid.0
    )))
}

fn extract_bitmap_payload(
    movie: &MovieSnapshot,
    cid: CharacterId,
) -> Result<BitmapAssetPayload, AuthorError> {
    let ent = movie.symbols.get(&cid).ok_or_else(|| {
        AuthorError::InvalidSpec(format!("missing bitmap symbol CharacterId({})", cid.0))
    })?;
    let slot = &movie.container.tags[ent.tag_index];
    let raw = movie.container.raw.as_slice();
    if let TagPayload::Parsed(ref typed) = slot.payload {
        match &**typed {
            TypedTag::DefineBitsLossless(b) => {
                let comp = b.zlib_bitmap_data.as_slice(raw);
                let expected = expected_lossless_len(
                    b.has_alpha,
                    b.bitmap_format,
                    b.width,
                    b.height,
                    b.bitmap_color_table_size,
                );
                let decompressed = decompress_zlib_payload(comp, expected.max(comp.len() * 4))?;
                return Ok(BitmapAssetPayload::LosslessRaw {
                    has_alpha: b.has_alpha,
                    bitmap_format: b.bitmap_format,
                    width: b.width,
                    height: b.height,
                    color_table_size: b.bitmap_color_table_size,
                    raw_pixels_b64: base64_encode(&decompressed),
                });
            }
            TypedTag::DefineBits(b) => {
                return Ok(BitmapAssetPayload::JpegRaw {
                    variant: 1,
                    deblock_param: None,
                    image_b64: base64_encode(b.jpeg_data.as_slice(raw)),
                    alpha_b64: None,
                });
            }
            TypedTag::DefineBitsJpeg2(b) => {
                return Ok(BitmapAssetPayload::JpegRaw {
                    variant: 2,
                    deblock_param: None,
                    image_b64: base64_encode(b.image_data.as_slice(raw)),
                    alpha_b64: None,
                });
            }
            TypedTag::DefineBitsJpeg3(b) => {
                return Ok(BitmapAssetPayload::JpegRaw {
                    variant: 3,
                    deblock_param: None,
                    image_b64: base64_encode(b.image_data.as_slice(raw)),
                    alpha_b64: Some(base64_encode(b.bitmap_alpha_data.as_slice(raw))),
                });
            }
            TypedTag::DefineBitsJpeg4(b) => {
                return Ok(BitmapAssetPayload::JpegRaw {
                    variant: 4,
                    deblock_param: Some(b.deblock_param),
                    image_b64: base64_encode(b.image_data.as_slice(raw)),
                    alpha_b64: Some(base64_encode(b.bitmap_alpha_data.as_slice(raw))),
                });
            }
            _ => {}
        }
    }
    Err(AuthorError::InvalidSpec(format!(
        "CharacterId({}) is not a supported parsed bitmap tag",
        cid.0
    )))
}

fn build_bitmap_tag(cid: CharacterId, payload: &BitmapAssetPayload) -> Result<TypedTag, AuthorError> {
    match payload {
        BitmapAssetPayload::LosslessRaw {
            has_alpha,
            bitmap_format,
            width,
            height,
            color_table_size,
            raw_pixels_b64,
        } => {
            let raw = base64_decode(raw_pixels_b64)?;
            let zlib_data = compress_zlib_payload(&raw, 6)?;
            Ok(TypedTag::DefineBitsLossless(DefineBitsLosslessTag {
                has_alpha: *has_alpha,
                id: cid,
                bitmap_format: *bitmap_format,
                width: *width,
                height: *height,
                bitmap_color_table_size: *color_table_size,
                zlib_bitmap_data: PayloadSlice::from_owned(zlib_data),
            }))
        }
        BitmapAssetPayload::Rgba8 {
            width,
            height,
            rgba_b64,
        } => {
            let rgba = base64_decode(rgba_b64)?;
            let expected = (*width as usize) * (*height as usize) * 4;
            if *width == 0 || *height == 0 || rgba.len() != expected {
                return Err(AuthorError::InvalidSpec(format!(
                    "Rgba8 buffer length {} does not match {}x{}x4",
                    rgba.len(),
                    width,
                    height
                )));
            }
            let mut argb = Vec::with_capacity(expected);
            for px in rgba.chunks_exact(4) {
                let a = u16::from(px[3]);
                let r = ((u16::from(px[0]) * a + 127) / 255) as u8;
                let g = ((u16::from(px[1]) * a + 127) / 255) as u8;
                let b = ((u16::from(px[2]) * a + 127) / 255) as u8;
                argb.extend_from_slice(&[px[3], r, g, b]);
            }
            let zlib_data = compress_zlib_payload(&argb, 6)?;
            Ok(TypedTag::DefineBitsLossless(DefineBitsLosslessTag {
                has_alpha: true,
                id: cid,
                bitmap_format: 5,
                width: *width,
                height: *height,
                bitmap_color_table_size: None,
                zlib_bitmap_data: PayloadSlice::from_owned(zlib_data),
            }))
        }
        BitmapAssetPayload::JpegRaw {
            variant,
            deblock_param,
            image_b64,
            alpha_b64,
        } => {
            let img = PayloadSlice::from_owned(base64_decode(image_b64)?);
            let alpha = match alpha_b64 {
                Some(a) => Some(PayloadSlice::from_owned(base64_decode(a)?)),
                None => None,
            };
            match variant {
                1 => Ok(TypedTag::DefineBits(DefineBitsTag {
                    id: cid,
                    jpeg_data: img,
                })),
                2 => Ok(TypedTag::DefineBitsJpeg2(DefineBitsJpeg2Tag {
                    id: cid,
                    image_data: img,
                })),
                3 => Ok(TypedTag::DefineBitsJpeg3(DefineBitsJpeg3Tag {
                    id: cid,
                    image_data: img,
                    bitmap_alpha_data: alpha.unwrap_or_else(|| PayloadSlice::from_owned(Vec::new())),
                })),
                4 => Ok(TypedTag::DefineBitsJpeg4(DefineBitsJpeg4Tag {
                    id: cid,
                    deblock_param: deblock_param.unwrap_or(0),
                    image_data: img,
                    bitmap_alpha_data: alpha.unwrap_or_else(|| PayloadSlice::from_owned(Vec::new())),
                })),
                other => Err(AuthorError::InvalidSpec(format!(
                    "unsupported JpegRaw variant {other}"
                ))),
            }
        }
    }
}

fn expected_lossless_len(
    has_alpha: bool,
    fmt: u8,
    width: u16,
    height: u16,
    ct_size: Option<u8>,
) -> usize {
    let w = usize::from(width);
    let h = usize::from(height);
    match fmt {
        3 => {
            let pal = (usize::from(ct_size.unwrap_or(0)) + 1) * if has_alpha { 4 } else { 3 };
            pal + ((w + 3) & !3) * h
        }
        4 if !has_alpha => ((w * 2 + 3) & !3) * h,
        5 => w * h * 4,
        _ => w * h * 4,
    }
}

fn set_movie_symbol_class_binding(
    working: &mut MovieSnapshot,
    cid: CharacterId,
    class_name: Option<&str>,
) {
    let mut updated = false;
    for slot in &mut working.container.tags {
        if slot.code != tag_code::SYMBOL_CLASS {
            continue;
        }
        if let TagPayload::Parsed(ref mut typed) = slot.payload {
            if let TypedTag::SymbolClass(ref mut sc) = Arc::make_mut(typed) {
                sc.symbols.retain(|s| s.id != cid);
                if let Some(cls) = class_name {
                    if !updated {
                        sc.symbols.push(AssetExport {
                            id: cid,
                            name: SwfString::from_utf8(cls),
                        });
                        updated = true;
                    }
                }
                slot.dirty = true;
            }
        }
    }
    working.container.tags.retain(|slot| {
        if let TagPayload::Parsed(ref t) = slot.payload {
            if let TypedTag::SymbolClass(ref sc) = **t {
                return !sc.symbols.is_empty();
            }
        }
        true
    });
    if let Some(cls) = class_name {
        if !updated {
            let pos = first_show_frame_pos(&working.container.tags);
            let sid = working.container.next_root_slot_id();
            working.container.insert_tag_respecting_clusters(
                pos,
                TagSlot::new_parsed(
                    sid,
                    TypedTag::SymbolClass(SymbolClassTag {
                        symbols: vec![AssetExport {
                            id: cid,
                            name: SwfString::from_utf8(cls),
                        }],
                    }),
                ),
            );
        }
        working.as3_symbol_bindings.insert(cid, cls.to_owned());
    } else {
        working.as3_symbol_bindings.remove(&cid);
    }
}

fn set_movie_export_names(working: &mut MovieSnapshot, cid: CharacterId, names: &[String]) {
    let mut inserted = false;
    for slot in &mut working.container.tags {
        if slot.code != tag_code::EXPORT_ASSETS {
            continue;
        }
        if let TagPayload::Parsed(ref mut typed) = slot.payload {
            if let TypedTag::ExportAssets(ref mut ea) = Arc::make_mut(typed) {
                ea.exports.retain(|e| e.id != cid);
                if !names.is_empty() && !inserted {
                    for n in names {
                        ea.exports.push(AssetExport {
                            id: cid,
                            name: SwfString::from_utf8(n),
                        });
                    }
                    inserted = true;
                }
                slot.dirty = true;
            }
        }
    }
    working.container.tags.retain(|slot| {
        if let TagPayload::Parsed(ref t) = slot.payload {
            if let TypedTag::ExportAssets(ref ea) = **t {
                return !ea.exports.is_empty();
            }
        }
        true
    });
    if !names.is_empty() {
        if !inserted {
            let pos = first_show_frame_pos(&working.container.tags);
            let sid = working.container.next_root_slot_id();
            working.container.insert_tag_respecting_clusters(
                pos,
                TagSlot::new_parsed(
                    sid,
                    TypedTag::ExportAssets(ExportAssetsTag {
                        exports: names
                            .iter()
                            .map(|n| AssetExport {
                                id: cid,
                                name: SwfString::from_utf8(n),
                            })
                            .collect(),
                    }),
                ),
            );
        }
        working.as2_exports.insert(cid, names.to_vec());
    } else {
        working.as2_exports.remove(&cid);
    }
}

fn ensure_doabc_before_symbol_class(working: &mut MovieSnapshot) {
    let first_sc = working
        .container
        .tags
        .iter()
        .position(|s| s.code == tag_code::SYMBOL_CLASS);
    let last_abc = working
        .container
        .tags
        .iter()
        .rposition(|s| matches!(s.code, tag_code::DO_ABC | tag_code::DO_ABC2));
    if let (Some(sc_pos), Some(abc_pos)) = (first_sc, last_abc) {
        if abc_pos > sc_pos {
            let mut extracted_sc = Vec::new();
            let mut remaining = Vec::with_capacity(working.container.tags.len());
            for slot in working.container.tags.drain(..) {
                if slot.code == tag_code::SYMBOL_CLASS {
                    extracted_sc.push(slot);
                } else {
                    remaining.push(slot);
                }
            }
            let ins_after = remaining
                .iter()
                .rposition(|s| matches!(s.code, tag_code::DO_ABC | tag_code::DO_ABC2))
                .map(|p| p + 1)
                .unwrap_or_else(|| first_show_frame_pos(&remaining));
            for (offset, slot) in extracted_sc.into_iter().enumerate() {
                remaining.insert(ins_after + offset, slot);
            }
            working.container.tags = remaining;
        }
    }
}

fn reindex_movie_symbols_and_bindings(working: &mut MovieSnapshot) {
    for (idx, slot) in working.container.tags.iter().enumerate() {
        for cid in slot.defined_ids() {
            if let Some(entry) = working.symbols.get_mut(&cid) {
                entry.tag_index = idx;
                entry.slot_id = slot.slot_id;
            } else if let TagPayload::Parsed(ref t) = slot.payload {
                let k_opt = match &**t {
                    TypedTag::DefineSprite(_) => Some(SymbolKind::Sprite),
                    TypedTag::DefineShape(_) => Some(SymbolKind::Shape),
                    TypedTag::DefineMorphShape(_) => Some(SymbolKind::MorphShape),
                    TypedTag::DefineEditText(_) => Some(SymbolKind::EditText),
                    TypedTag::DefineText(_) => Some(SymbolKind::StaticText),
                    TypedTag::DefineButton(_) | TypedTag::DefineButton2(_) => {
                        Some(SymbolKind::Button)
                    }
                    TypedTag::DefineBits(_)
                    | TypedTag::DefineBitsJpeg2(_)
                    | TypedTag::DefineBitsJpeg3(_)
                    | TypedTag::DefineBitsJpeg4(_)
                    | TypedTag::DefineBitsLossless(_) => Some(SymbolKind::Bitmap),
                    TypedTag::DefineBinaryData(_) => Some(SymbolKind::BinaryData),
                    TypedTag::DefineFont(_) | TypedTag::DefineFont2(_) => Some(SymbolKind::Font),
                    _ => None,
                };
                if let Some(kind) = k_opt {
                    working.symbols.insert(
                        cid,
                        SymbolEntry {
                            kind,
                            tag_index: idx,
                            slot_id: slot.slot_id,
                        },
                    );
                }
            }
        }
    }
    working.rescan_as3_symbol_bindings();
}

fn first_show_frame_pos(tags: &[TagSlot]) -> usize {
    tags.iter()
        .position(|s| s.code == tag_code::SHOW_FRAME)
        .unwrap_or_else(|| tags.len().saturating_sub(1))
}

fn find_frame_show_pos(tags: &[TagSlot], want_frame: u16) -> Result<usize, AuthorError> {
    let target = want_frame.max(1);
    let mut cur = 1u16;
    for (idx, slot) in tags.iter().enumerate() {
        if slot.code == tag_code::SHOW_FRAME {
            if cur == target {
                return Ok(idx);
            }
            cur = cur.saturating_add(1);
        }
    }
    Err(AuthorError::InvalidSpec(format!(
        "target frame {target} out of timeline range"
    )))
}

fn as2_owner_cid(target: &As2Target) -> CharacterId {
    match target {
        As2Target::RootFrameAction { .. } | As2Target::RootClipEvent { .. } => CharacterId::STAGE,
        As2Target::SymbolInit { symbol }
        | As2Target::SymbolFrameAction { symbol, .. }
        | As2Target::SymbolClipEvent { symbol, .. } => *symbol,
        As2Target::ButtonCond { button, .. } => *button,
    }
}

fn extract_as2_button_cond_mask(prog: &afdec_avm1::As2Program) -> Option<u16> {
    if prog.items.len() != 1 {
        return None;
    }
    let As2Item::EventHandler(ev) = &prog.items[0] else {
        return None;
    };
    let EventTrigger::ButtonCond(specs) = &ev.trigger else {
        return None;
    };
    let mut mask = 0u16;
    for s in specs {
        match s {
            EventSpec::Named(name) => {
                for &(bit, label) in button_cond::ALL_NAMED {
                    if label.eq_ignore_ascii_case(name) {
                        mask |= bit;
                    }
                }
            }
            EventSpec::KeyPress(kc) => {
                mask |= (u16::from(*kc) & 0x7F) << 9;
            }
        }
    }
    (mask != 0).then_some(mask)
}

// Pure-Rust RFC 4648 Base64 codec (`#![forbid(unsafe_code)]`, zero external deps)
const B64_ALPHABET: &[u8; 64] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn base64_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = u32::from(chunk.get(1).copied().unwrap_or(0));
        let b2 = u32::from(chunk.get(2).copied().unwrap_or(0));
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(B64_ALPHABET[((n >> 18) & 0x3F) as usize] as char);
        out.push(B64_ALPHABET[((n >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            out.push(B64_ALPHABET[((n >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(B64_ALPHABET[(n & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

fn base64_decode(s: &str) -> Result<Vec<u8>, AuthorError> {
    let clean: Vec<u8> = s
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    if clean.len() % 4 != 0 {
        return Err(AuthorError::InvalidSpec(
            "invalid base64 length in recipe payload".to_owned(),
        ));
    }
    let val = |b: u8| -> Result<u32, AuthorError> {
        match b {
            b'A'..=b'Z' => Ok(u32::from(b - b'A')),
            b'a'..=b'z' => Ok(u32::from(b - b'a') + 26),
            b'0'..=b'9' => Ok(u32::from(b - b'0') + 52),
            b'+' => Ok(62),
            b'/' => Ok(63),
            _ => Err(AuthorError::InvalidSpec(format!(
                "invalid base64 byte 0x{b:02X}"
            ))),
        }
    };
    let mut out = Vec::with_capacity((clean.len() / 4) * 3);
    for chunk in clean.chunks_exact(4) {
        let a = val(chunk[0])?;
        let b = val(chunk[1])?;
        let c = if chunk[2] == b'=' { 0 } else { val(chunk[2])? };
        let d = if chunk[3] == b'=' { 0 } else { val(chunk[3])? };
        let n = (a << 18) | (b << 12) | (c << 6) | d;
        out.push(((n >> 16) & 0xFF) as u8);
        if chunk[2] != b'=' {
            out.push(((n >> 8) & 0xFF) as u8);
        }
        if chunk[3] != b'=' {
            out.push((n & 0xFF) as u8);
        }
    }
    Ok(out)
}

// Compile-time `Send + Sync` guarantee across all public recipe types.
const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<RecipeParamValue>();
    assert_send_sync::<RecipeMetadata>();
    assert_send_sync::<MovieTargetAnchor>();
    assert_send_sync::<CodeTargetAnchor>();
    assert_send_sync::<SymbolTargetAnchor>();
    assert_send_sync::<SemanticTargetAnchor>();
    assert_send_sync::<RecipeStep>();
    assert_send_sync::<SemanticPatchRecipe>();
    assert_send_sync::<RecipeApplyOptions>();
    assert_send_sync::<RelocatedRecipePlan>();
    assert_send_sync::<RecipeExecutionReport>();
};
