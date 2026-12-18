//! DisplayList Timeline State Machine Lifter (`TimelineLifter`), `MotionSegment` Tween Compactor,
//! and Dirty-Only Minimal Lowerer (`TimelineLowerer`) (`docs/spec/02` §2).

use crate::error::GraphError;
use afdec_avm1::clip_event;
use afdec_core::{
    As2Target, CharacterId, CodeUri, ColorTransform, Fixed16, Fixed8, Matrix2D, Rgba, TagSlotId,
    TrackId,
};
use afdec_swf::tag::{
    BlendMode, ClipActions, DefineSpriteTag, FrameLabelTag, PlaceObject2Tag, PlaceObject3Tag,
    RemoveObject2Tag, SceneFrameLabelRecord, SwfFilter,
};
use afdec_swf::{tag_code, SwfCodepage, SwfContainer, SwfString, TagPayload, TagSlot, TypedTag};
use rustc_hash::{FxHashMap, FxHashSet};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Serializable, bit-exact mirror of `afdec_swf::tag::BlendMode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BlendModeSpec {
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

impl From<BlendMode> for BlendModeSpec {
    fn from(v: BlendMode) -> Self {
        match v {
            BlendMode::Normal => Self::Normal,
            BlendMode::Layer => Self::Layer,
            BlendMode::Multiply => Self::Multiply,
            BlendMode::Screen => Self::Screen,
            BlendMode::Lighten => Self::Lighten,
            BlendMode::Darken => Self::Darken,
            BlendMode::Difference => Self::Difference,
            BlendMode::Add => Self::Add,
            BlendMode::Subtract => Self::Subtract,
            BlendMode::Invert => Self::Invert,
            BlendMode::Alpha => Self::Alpha,
            BlendMode::Erase => Self::Erase,
            BlendMode::Overlay => Self::Overlay,
            BlendMode::Hardlight => Self::Hardlight,
            BlendMode::Raw(raw) => Self::Raw(raw),
        }
    }
}

impl From<BlendModeSpec> for BlendMode {
    fn from(v: BlendModeSpec) -> Self {
        match v {
            BlendModeSpec::Normal => Self::Normal,
            BlendModeSpec::Layer => Self::Layer,
            BlendModeSpec::Multiply => Self::Multiply,
            BlendModeSpec::Screen => Self::Screen,
            BlendModeSpec::Lighten => Self::Lighten,
            BlendModeSpec::Darken => Self::Darken,
            BlendModeSpec::Difference => Self::Difference,
            BlendModeSpec::Add => Self::Add,
            BlendModeSpec::Subtract => Self::Subtract,
            BlendModeSpec::Invert => Self::Invert,
            BlendModeSpec::Alpha => Self::Alpha,
            BlendModeSpec::Erase => Self::Erase,
            BlendModeSpec::Overlay => Self::Overlay,
            BlendModeSpec::Hardlight => Self::Hardlight,
            BlendModeSpec::Raw(raw) => Self::Raw(raw),
        }
    }
}

/// Serializable, bit-exact mirror of `afdec_swf::tag::SwfFilter` (all 8 Flash surface filters).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum FilterSpec {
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

impl From<&SwfFilter> for FilterSpec {
    fn from(f: &SwfFilter) -> Self {
        match f {
            SwfFilter::DropShadow {
                color,
                blur_x,
                blur_y,
                angle,
                distance,
                strength,
                flags,
            } => Self::DropShadow {
                color: *color,
                blur_x: *blur_x,
                blur_y: *blur_y,
                angle: *angle,
                distance: *distance,
                strength: *strength,
                flags: *flags,
            },
            SwfFilter::Blur {
                blur_x,
                blur_y,
                flags,
            } => Self::Blur {
                blur_x: *blur_x,
                blur_y: *blur_y,
                flags: *flags,
            },
            SwfFilter::Glow {
                color,
                blur_x,
                blur_y,
                strength,
                flags,
            } => Self::Glow {
                color: *color,
                blur_x: *blur_x,
                blur_y: *blur_y,
                strength: *strength,
                flags: *flags,
            },
            SwfFilter::Bevel {
                shadow_color,
                highlight_color,
                blur_x,
                blur_y,
                angle,
                distance,
                strength,
                flags,
            } => Self::Bevel {
                shadow_color: *shadow_color,
                highlight_color: *highlight_color,
                blur_x: *blur_x,
                blur_y: *blur_y,
                angle: *angle,
                distance: *distance,
                strength: *strength,
                flags: *flags,
            },
            SwfFilter::GradientGlow {
                colors,
                ratios,
                blur_x,
                blur_y,
                angle,
                distance,
                strength,
                flags,
            } => Self::GradientGlow {
                colors: colors.clone(),
                ratios: ratios.clone(),
                blur_x: *blur_x,
                blur_y: *blur_y,
                angle: *angle,
                distance: *distance,
                strength: *strength,
                flags: *flags,
            },
            SwfFilter::Convolution {
                matrix_x,
                matrix_y,
                divisor_bits,
                bias_bits,
                matrix_bits,
                default_color,
                flags,
            } => Self::Convolution {
                matrix_x: *matrix_x,
                matrix_y: *matrix_y,
                divisor_bits: *divisor_bits,
                bias_bits: *bias_bits,
                matrix_bits: matrix_bits.clone(),
                default_color: *default_color,
                flags: *flags,
            },
            SwfFilter::ColorMatrix { matrix_bits } => Self::ColorMatrix {
                matrix_bits: *matrix_bits,
            },
            SwfFilter::GradientBevel {
                colors,
                ratios,
                blur_x,
                blur_y,
                angle,
                distance,
                strength,
                flags,
            } => Self::GradientBevel {
                colors: colors.clone(),
                ratios: ratios.clone(),
                blur_x: *blur_x,
                blur_y: *blur_y,
                angle: *angle,
                distance: *distance,
                strength: *strength,
                flags: *flags,
            },
        }
    }
}

impl From<&FilterSpec> for SwfFilter {
    fn from(f: &FilterSpec) -> Self {
        match f {
            FilterSpec::DropShadow {
                color,
                blur_x,
                blur_y,
                angle,
                distance,
                strength,
                flags,
            } => Self::DropShadow {
                color: *color,
                blur_x: *blur_x,
                blur_y: *blur_y,
                angle: *angle,
                distance: *distance,
                strength: *strength,
                flags: *flags,
            },
            FilterSpec::Blur {
                blur_x,
                blur_y,
                flags,
            } => Self::Blur {
                blur_x: *blur_x,
                blur_y: *blur_y,
                flags: *flags,
            },
            FilterSpec::Glow {
                color,
                blur_x,
                blur_y,
                strength,
                flags,
            } => Self::Glow {
                color: *color,
                blur_x: *blur_x,
                blur_y: *blur_y,
                strength: *strength,
                flags: *flags,
            },
            FilterSpec::Bevel {
                shadow_color,
                highlight_color,
                blur_x,
                blur_y,
                angle,
                distance,
                strength,
                flags,
            } => Self::Bevel {
                shadow_color: *shadow_color,
                highlight_color: *highlight_color,
                blur_x: *blur_x,
                blur_y: *blur_y,
                angle: *angle,
                distance: *distance,
                strength: *strength,
                flags: *flags,
            },
            FilterSpec::GradientGlow {
                colors,
                ratios,
                blur_x,
                blur_y,
                angle,
                distance,
                strength,
                flags,
            } => Self::GradientGlow {
                colors: colors.clone(),
                ratios: ratios.clone(),
                blur_x: *blur_x,
                blur_y: *blur_y,
                angle: *angle,
                distance: *distance,
                strength: *strength,
                flags: *flags,
            },
            FilterSpec::Convolution {
                matrix_x,
                matrix_y,
                divisor_bits,
                bias_bits,
                matrix_bits,
                default_color,
                flags,
            } => Self::Convolution {
                matrix_x: *matrix_x,
                matrix_y: *matrix_y,
                divisor_bits: *divisor_bits,
                bias_bits: *bias_bits,
                matrix_bits: matrix_bits.clone(),
                default_color: *default_color,
                flags: *flags,
            },
            FilterSpec::ColorMatrix { matrix_bits } => Self::ColorMatrix {
                matrix_bits: *matrix_bits,
            },
            FilterSpec::GradientBevel {
                colors,
                ratios,
                blur_x,
                blur_y,
                angle,
                distance,
                strength,
                flags,
            } => Self::GradientBevel {
                colors: colors.clone(),
                ratios: ratios.clone(),
                blur_x: *blur_x,
                blur_y: *blur_y,
                angle: *angle,
                distance: *distance,
                strength: *strength,
                flags: *flags,
            },
        }
    }
}

/// Interpolation model fitted to a contiguous sequence of keyframes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum MotionInterpolation {
    Linear,
    Quadratic,
}

/// Compact tween segment folded from consecutive affine/alpha keyframes (`docs/spec/02` §2.1.2).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MotionSegment {
    pub start_frame: u16,
    pub end_frame: u16,
    pub keyframe_count: u16,
    pub kind: MotionInterpolation,
    pub start_matrix: Matrix2D,
    pub end_matrix: Matrix2D,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mid_matrix: Option<Matrix2D>,
    pub start_alpha: f32,
    pub end_alpha: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mid_alpha: Option<f32>,
    pub summary: String,
}

/// Frame label entry (`FrameLabel`, Tag 43).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct FrameLabelEntry {
    pub frame: u16,
    pub name: String,
    pub is_anchor: bool,
}

/// Script binding attached to a specific 1-based timeline frame.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct FrameScriptBinding {
    pub frame: u16,
    pub action_index: u32,
    pub uri: CodeUri,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tag_slot: Option<TagSlotId>,
}

/// Non-DisplayList per-frame tag preserved losslessly across dirty timeline lowering.
#[derive(Debug, Clone)]
pub struct PassthroughFrameTag {
    pub frame: u16,
    pub slot: TagSlot,
}

/// Per-frame delta keyframe on a [`TimelineTrack`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct TrackKeyframe {
    pub frame: u16,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub matrix: Option<Matrix2D>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub color_transform: Option<ColorTransform>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ratio: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub filters: Option<Vec<FilterSpec>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub blend_mode: Option<BlendModeSpec>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_as_bitmap: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub visible: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub background_color: Option<Rgba>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name_override: Option<String>,
}

impl TrackKeyframe {
    /// Creates an empty delta keyframe at `frame`.
    pub fn empty(frame: u16) -> Self {
        Self {
            frame,
            matrix: None,
            color_transform: None,
            ratio: None,
            filters: None,
            blend_mode: None,
            cache_as_bitmap: None,
            visible: None,
            background_color: None,
            name_override: None,
        }
    }

    fn merge_delta(&mut self, other: &Self) {
        if other.matrix.is_some() {
            self.matrix = other.matrix;
        }
        if other.color_transform.is_some() {
            self.color_transform = other.color_transform;
        }
        if other.ratio.is_some() {
            self.ratio = other.ratio;
        }
        if other.filters.is_some() {
            self.filters = other.filters.clone();
        }
        if other.blend_mode.is_some() {
            self.blend_mode = other.blend_mode;
        }
        if other.cache_as_bitmap.is_some() {
            self.cache_as_bitmap = other.cache_as_bitmap;
        }
        if other.visible.is_some() {
            self.visible = other.visible;
        }
        if other.background_color.is_some() {
            self.background_color = other.background_color;
        }
        if other.name_override.is_some() {
            self.name_override = other.name_override.clone();
        }
    }
}

/// Lifted lifespan track of a single DisplayList child instance (`docs/spec/02` §2.2).
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct TimelineTrack {
    pub track_id: TrackId,
    pub depth: u16,
    pub character_id: CharacterId,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub class_name: Option<String>,
    #[serde(default)]
    pub has_image: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instance_name: Option<String>,
    pub start_frame: u16,
    pub end_frame: u16,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub clip_depth: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub replaced_from_track_id: Option<TrackId>,
    pub clip_actions: Vec<CodeUri>,
    /// Preserved raw AVM1 `CLIPACTIONS` for lossless dirty lowering (skipped in JSON views).
    #[serde(skip)]
    pub raw_clip_actions: Option<ClipActions>,
    pub keyframes: Vec<TrackKeyframe>,
    pub motion_segments: Vec<MotionSegment>,
}

/// Effective evaluated DisplayList state at a specific `(frame, depth)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EffectiveFrameInstance {
    pub track_id: TrackId,
    pub depth: u16,
    pub character_id: CharacterId,
    pub class_name: Option<String>,
    pub instance_name: Option<String>,
    pub clip_depth: Option<u16>,
    pub matrix: Matrix2D,
    pub color_transform: ColorTransform,
    pub ratio: Option<u16>,
    pub filters: Option<Vec<FilterSpec>>,
    pub blend_mode: Option<BlendModeSpec>,
    pub cache_as_bitmap: Option<bool>,
    pub visible: Option<bool>,
    pub background_color: Option<Rgba>,
}

/// Complete lifted timeline model for the root stage (`CharacterId::STAGE`) or a `DefineSprite`.
#[derive(Debug, Clone)]
pub struct TimelineModel {
    pub owner: CharacterId,
    pub frame_count: u16,
    pub labels: Vec<FrameLabelEntry>,
    pub tracks: Vec<TimelineTrack>,
    pub frame_scripts: Vec<FrameScriptBinding>,
    pub passthrough_frame_tags: Vec<PassthroughFrameTag>,
    /// Untouched timelines (`dirty == false`) bypass [`TimelineLowerer`] for 100% verbatim byte output.
    pub dirty: bool,
}

impl TimelineModel {
    /// Evaluates the exact effective DisplayList snapshot at 1-based `frame`, keyed by `depth`.
    pub fn evaluate_frame(&self, frame: u16) -> BTreeMap<u16, EffectiveFrameInstance> {
        let mut out = BTreeMap::new();
        for tr in &self.tracks {
            if frame < tr.start_frame || frame > tr.end_frame {
                continue;
            }
            let mut matrix = Matrix2D::IDENTITY;
            let mut color_transform = ColorTransform::IDENTITY;
            let mut ratio = None;
            let mut filters = None;
            let mut blend_mode = None;
            let mut cache_as_bitmap = None;
            let mut visible = None;
            let mut background_color = None;
            let mut instance_name = tr.instance_name.clone();

            for kf in &tr.keyframes {
                if kf.frame > frame {
                    break;
                }
                if let Some(m) = kf.matrix {
                    matrix = m;
                }
                if let Some(c) = kf.color_transform {
                    color_transform = c;
                }
                if let Some(r) = kf.ratio {
                    ratio = Some(r);
                }
                if let Some(ref f) = kf.filters {
                    filters = Some(f.clone());
                }
                if let Some(b) = kf.blend_mode {
                    blend_mode = Some(b);
                }
                if let Some(cb) = kf.cache_as_bitmap {
                    cache_as_bitmap = Some(cb);
                }
                if let Some(v) = kf.visible {
                    visible = Some(v);
                }
                if let Some(bg) = kf.background_color {
                    background_color = Some(bg);
                }
                if let Some(ref n) = kf.name_override {
                    instance_name = Some(n.clone());
                }
            }

            out.insert(
                tr.depth,
                EffectiveFrameInstance {
                    track_id: tr.track_id,
                    depth: tr.depth,
                    character_id: tr.character_id,
                    class_name: tr.class_name.clone(),
                    instance_name,
                    clip_depth: tr.clip_depth,
                    matrix,
                    color_transform,
                    ratio,
                    filters,
                    blend_mode,
                    cache_as_bitmap,
                    visible,
                    background_color,
                },
            );
        }
        out
    }

    /// Allocates the next unused [`TrackId`] in this timeline.
    pub fn next_track_id(&self) -> TrackId {
        let max = self.tracks.iter().map(|t| t.track_id.0).max().unwrap_or(0);
        TrackId(max.saturating_add(1))
    }

    /// Mounts a new child instance track onto this timeline, automatically marking it `dirty = true`.
    #[allow(clippy::too_many_arguments)]
    pub fn add_track(
        &mut self,
        depth: u16,
        character_id: CharacterId,
        instance_name: Option<String>,
        start_frame: u16,
        end_frame: u16,
        clip_depth: Option<u16>,
        initial_keyframe: TrackKeyframe,
    ) -> Result<TrackId, GraphError> {
        if start_frame == 0 || start_frame > end_frame {
            return Err(GraphError::TopologyViolation(format!(
                "invalid track frame range {start_frame}..={end_frame}"
            )));
        }
        if end_frame > self.frame_count {
            self.frame_count = end_frame;
        }
        // Check depth conflict before mutating.
        for existing in &self.tracks {
            if existing.depth == depth
                && existing.start_frame <= end_frame
                && start_frame <= existing.end_frame
            {
                return Err(GraphError::TopologyViolation(format!(
                    "depth {depth} conflict between existing track {} ({}..={}) and new track ({start_frame}..={end_frame})",
                    existing.track_id.0, existing.start_frame, existing.end_frame
                )));
            }
        }
        let track_id = self.next_track_id();
        let mut kf = initial_keyframe;
        kf.frame = start_frame;
        self.tracks.push(TimelineTrack {
            track_id,
            depth,
            character_id,
            class_name: None,
            has_image: false,
            instance_name,
            start_frame,
            end_frame,
            clip_depth,
            replaced_from_track_id: None,
            clip_actions: Vec::new(),
            raw_clip_actions: None,
            keyframes: vec![kf],
            motion_segments: Vec::new(),
        });
        self.tracks
            .sort_by_key(|t| (t.start_frame, t.depth, t.track_id));
        self.dirty = true;
        Ok(track_id)
    }

    /// Replaces the character occupying `depth` starting at `replace_frame..=end_frame`,
    /// truncating the predecessor track at `replace_frame - 1` and inheriting unspecified
    /// display attributes (`PlaceObject2/3` `is_move = true && has_character = true`).
    pub fn replace_track(
        &mut self,
        depth: u16,
        replace_frame: u16,
        end_frame: u16,
        new_character_id: CharacterId,
        override_keyframe: TrackKeyframe,
    ) -> Result<TrackId, GraphError> {
        if replace_frame < 2 || replace_frame > end_frame {
            return Err(GraphError::TopologyViolation(format!(
                "replace_track requires 2 <= replace_frame <= end_frame, got {replace_frame}..={end_frame}"
            )));
        }
        let pred_idx = self
            .tracks
            .iter()
            .position(|t| {
                t.depth == depth
                    && t.start_frame < replace_frame
                    && (replace_frame <= t.end_frame || t.end_frame + 1 == replace_frame)
            })
            .ok_or_else(|| {
                GraphError::TopologyViolation(format!(
                    "no predecessor track occupying depth {depth} before frame {replace_frame}"
                ))
            })?;
        let pred_tid = self.tracks[pred_idx].track_id;
        for (idx, existing) in self.tracks.iter().enumerate() {
            if idx != pred_idx
                && existing.depth == depth
                && existing.start_frame <= end_frame
                && replace_frame <= existing.end_frame
            {
                return Err(GraphError::TopologyViolation(format!(
                    "depth {depth} conflict with track {} ({}..={}) during replace at {replace_frame}..={end_frame}",
                    existing.track_id.0, existing.start_frame, existing.end_frame
                )));
            }
        }
        if end_frame > self.frame_count {
            self.frame_count = end_frame;
        }

        // Compute effective attributes of predecessor up through `replace_frame - 1`, then truncate it.
        let (inh_name, inh_clip, mut eff_kf) = {
            let pred = &mut self.tracks[pred_idx];
            let mut folded = TrackKeyframe::empty(replace_frame);
            folded.matrix = Some(Matrix2D::IDENTITY);
            for kf in pred.keyframes.iter().filter(|k| k.frame < replace_frame) {
                folded.merge_delta(kf);
            }
            pred.end_frame = replace_frame - 1;
            pred.keyframes.retain(|k| k.frame < replace_frame);
            pred.motion_segments = compact_motion_segments(&pred.keyframes);
            (
                folded
                    .name_override
                    .take()
                    .or_else(|| pred.instance_name.clone()),
                pred.clip_depth,
                folded,
            )
        };

        eff_kf.merge_delta(&override_keyframe);
        eff_kf.frame = replace_frame;
        let new_name = eff_kf.name_override.take().or(inh_name);

        let track_id = self.next_track_id();
        self.tracks.push(TimelineTrack {
            track_id,
            depth,
            character_id: new_character_id,
            class_name: None,
            has_image: false,
            instance_name: new_name,
            start_frame: replace_frame,
            end_frame,
            clip_depth: inh_clip,
            replaced_from_track_id: Some(pred_tid),
            clip_actions: Vec::new(),
            raw_clip_actions: None,
            keyframes: vec![eff_kf],
            motion_segments: Vec::new(),
        });
        self.tracks
            .sort_by_key(|t| (t.start_frame, t.depth, t.track_id));
        self.dirty = true;
        Ok(track_id)
    }

    /// Removes a track by [`TrackId`], marking the timeline `dirty = true`.
    pub fn remove_track(&mut self, track_id: TrackId) -> bool {
        let before = self.tracks.len();
        self.tracks.retain(|t| t.track_id != track_id);
        if self.tracks.len() != before {
            self.dirty = true;
            true
        } else {
            false
        }
    }

    /// Renames a track's instance name, marking the timeline `dirty = true`.
    pub fn rename_instance(
        &mut self,
        track_id: TrackId,
        new_name: Option<String>,
    ) -> Result<(), GraphError> {
        let tr = self
            .tracks
            .iter_mut()
            .find(|t| t.track_id == track_id)
            .ok_or_else(|| {
                GraphError::InvalidOperation(format!("track {} not found", track_id.0))
            })?;
        tr.instance_name = new_name;
        for kf in &mut tr.keyframes {
            kf.name_override = None;
        }
        self.dirty = true;
        Ok(())
    }

    /// Inserts or merges a [`TrackKeyframe`] on `track_id` and recomputes its `motion_segments`.
    pub fn set_keyframe(
        &mut self,
        track_id: TrackId,
        keyframe: TrackKeyframe,
    ) -> Result<(), GraphError> {
        let tr = self
            .tracks
            .iter_mut()
            .find(|t| t.track_id == track_id)
            .ok_or_else(|| {
                GraphError::InvalidOperation(format!("track {} not found", track_id.0))
            })?;
        if keyframe.frame < tr.start_frame || keyframe.frame > tr.end_frame {
            return Err(GraphError::TopologyViolation(format!(
                "keyframe frame {} outside track {} span {}..={}",
                keyframe.frame, track_id.0, tr.start_frame, tr.end_frame
            )));
        }
        if let Some(existing) = tr.keyframes.iter_mut().find(|k| k.frame == keyframe.frame) {
            existing.merge_delta(&keyframe);
        } else {
            tr.keyframes.push(keyframe);
            tr.keyframes.sort_by_key(|k| k.frame);
        }
        tr.motion_segments = compact_motion_segments(&tr.keyframes);
        self.dirty = true;
        Ok(())
    }

    /// Updates `clip_depth` on `track_id`, marking the timeline `dirty = true`.
    pub fn set_clip_depth(
        &mut self,
        track_id: TrackId,
        clip_depth: Option<u16>,
    ) -> Result<(), GraphError> {
        let tr = self
            .tracks
            .iter_mut()
            .find(|t| t.track_id == track_id)
            .ok_or_else(|| {
                GraphError::InvalidOperation(format!("track {} not found", track_id.0))
            })?;
        tr.clip_depth = clip_depth;
        self.dirty = true;
        Ok(())
    }

    /// Adds a frame label at 1-based `frame`, marking the timeline `dirty = true`.
    pub fn add_frame_label(&mut self, frame: u16, name: impl Into<String>, is_anchor: bool) {
        if frame > self.frame_count {
            self.frame_count = frame;
        }
        self.labels.push(FrameLabelEntry {
            frame,
            name: name.into(),
            is_anchor,
        });
        self.labels.sort_by_key(|l| l.frame);
        self.dirty = true;
    }

    /// Atomically resizes `frame_count` (clamped to `>= 1`), optionally extending tracks that
    /// previously ran through the final frame when growing, and cleanly trimming tracks, keyframes,
    /// and labels beyond `new_frame_count` when shrinking.
    pub fn set_frame_count(&mut self, frame_count: u16, extend_active_tracks: bool) {
        let target = frame_count.max(1);
        let old = self.frame_count;
        if target > old && extend_active_tracks && old > 0 {
            for tr in &mut self.tracks {
                if tr.end_frame == old {
                    tr.end_frame = target;
                }
            }
        } else if target < old {
            self.labels.retain(|l| l.frame <= target);
            self.tracks.retain(|t| t.start_frame <= target);
            for tr in &mut self.tracks {
                if tr.end_frame > target {
                    tr.end_frame = target;
                    tr.keyframes.retain(|k| k.frame <= target);
                    tr.motion_segments = compact_motion_segments(&tr.keyframes);
                }
            }
        }
        self.frame_count = target;
        self.dirty = true;
    }

    /// Extends or shortens `track_id`'s `end_frame` atomically while enforcing depth non-overlap
    /// and auto-expanding `self.frame_count` if `new_end_frame > self.frame_count`.
    pub fn extend_track(
        &mut self,
        track_id: TrackId,
        new_end_frame: u16,
    ) -> Result<(), GraphError> {
        let idx = self
            .tracks
            .iter()
            .position(|t| t.track_id == track_id)
            .ok_or_else(|| {
                GraphError::InvalidOperation(format!("track {} not found", track_id.0))
            })?;
        let start_frame = self.tracks[idx].start_frame;
        let depth = self.tracks[idx].depth;
        if new_end_frame < start_frame {
            return Err(GraphError::TopologyViolation(format!(
                "extend_track new_end_frame {new_end_frame} < track {} start_frame {start_frame}",
                track_id.0
            )));
        }
        for (other_idx, existing) in self.tracks.iter().enumerate() {
            if other_idx != idx
                && existing.depth == depth
                && existing.start_frame <= new_end_frame
                && start_frame <= existing.end_frame
            {
                return Err(GraphError::TopologyViolation(format!(
                    "depth {depth} conflict between track {} ({start_frame}..={new_end_frame}) and track {} ({}..={})",
                    track_id.0, existing.track_id.0, existing.start_frame, existing.end_frame
                )));
            }
        }
        if new_end_frame > self.frame_count {
            self.frame_count = new_end_frame;
        }
        let tr = &mut self.tracks[idx];
        let shrunk = new_end_frame < tr.end_frame;
        tr.end_frame = new_end_frame;
        if shrunk {
            tr.keyframes.retain(|k| k.frame <= new_end_frame);
            tr.motion_segments = compact_motion_segments(&tr.keyframes);
        }
        self.dirty = true;
        Ok(())
    }

    /// Removes a delta keyframe at `frame` (`frame > start_frame`) from `track_id`, recomputing
    /// `motion_segments` once.
    pub fn remove_keyframe(&mut self, track_id: TrackId, frame: u16) -> Result<bool, GraphError> {
        let tr = self
            .tracks
            .iter_mut()
            .find(|t| t.track_id == track_id)
            .ok_or_else(|| {
                GraphError::InvalidOperation(format!("track {} not found", track_id.0))
            })?;
        if frame == tr.start_frame {
            return Err(GraphError::InvalidOperation(format!(
                "cannot remove initial placement keyframe at start_frame {} of track {}",
                tr.start_frame, track_id.0
            )));
        }
        let before = tr.keyframes.len();
        tr.keyframes.retain(|k| k.frame != frame);
        let removed = tr.keyframes.len() != before;
        if removed {
            tr.motion_segments = compact_motion_segments(&tr.keyframes);
            self.dirty = true;
        }
        Ok(removed)
    }

    /// Synthesizes smooth per-frame affine & color-transform tween keyframes across
    /// `start_frame..=end_frame` on `track_id` (`easing` in `[-1.0, 1.0]`, where negative eases in
    /// and positive eases out) in a single pass, calling `compact_motion_segments` only once.
    pub fn set_tween(
        &mut self,
        track_id: TrackId,
        start_frame: u16,
        end_frame: u16,
        target_matrix: Option<Matrix2D>,
        target_color_transform: Option<ColorTransform>,
        easing: f32,
    ) -> Result<usize, GraphError> {
        if !easing.is_finite() {
            return Err(GraphError::InvalidOperation(
                "set_tween easing must be a finite float".to_owned(),
            ));
        }
        if start_frame == 0 || start_frame >= end_frame {
            return Err(GraphError::TopologyViolation(format!(
                "set_tween requires 1 <= start_frame < end_frame, got {start_frame}..={end_frame}"
            )));
        }
        let idx = self
            .tracks
            .iter()
            .position(|t| t.track_id == track_id)
            .ok_or_else(|| {
                GraphError::InvalidOperation(format!("track {} not found", track_id.0))
            })?;
        if start_frame < self.tracks[idx].start_frame {
            return Err(GraphError::TopologyViolation(format!(
                "set_tween start_frame {start_frame} precedes track {} start_frame {}",
                track_id.0, self.tracks[idx].start_frame
            )));
        }
        if end_frame > self.tracks[idx].end_frame {
            self.extend_track(track_id, end_frame)?;
        }

        let tr = &mut self.tracks[idx];
        // Evaluate effective matrix & color_transform at `start_frame`.
        let mut m0 = Matrix2D::IDENTITY;
        let mut c0 = ColorTransform::IDENTITY;
        for kf in &tr.keyframes {
            if kf.frame > start_frame {
                break;
            }
            if let Some(m) = kf.matrix {
                m0 = m;
            }
            if let Some(c) = kf.color_transform {
                c0 = c;
            }
        }

        let ease_clamped = f64::from(easing.clamp(-1.0, 1.0));
        let span = f64::from(end_frame - start_frame);
        let mut written = 0usize;

        for f in (start_frame + 1)..=end_frame {
            let u = f64::from(f - start_frame) / span;
            // Flash classic quadratic ease: t = u * (1 + ease * (1 - u))
            let t = (u * (1.0 + ease_clamped * (1.0 - u))).clamp(0.0, 1.0);
            let interp_m = target_matrix.map(|m1| lerp_matrix2d(m0, m1, t));
            let interp_c = target_color_transform.map(|c1| lerp_color_transform(c0, c1, t));

            let delta = TrackKeyframe {
                frame: f,
                matrix: interp_m,
                color_transform: interp_c,
                ratio: None,
                filters: None,
                blend_mode: None,
                cache_as_bitmap: None,
                visible: None,
                background_color: None,
                name_override: None,
            };
            if let Some(existing) = tr.keyframes.iter_mut().find(|k| k.frame == f) {
                existing.merge_delta(&delta);
            } else {
                tr.keyframes.push(delta);
            }
            written += 1;
        }
        tr.keyframes.sort_by_key(|k| k.frame);
        tr.motion_segments = compact_motion_segments(&tr.keyframes);
        self.dirty = true;
        Ok(written)
    }

    /// Bulk-clears all tracks on this timeline (or only tracks whose `depth` lies in `min..=max`),
    /// returning the number of removed tracks.
    pub fn clear_tracks(&mut self, depth_range: Option<[u16; 2]>) -> usize {
        let before = self.tracks.len();
        match depth_range {
            Some([d_min, d_max]) => {
                let lo = d_min.min(d_max);
                let hi = d_min.max(d_max);
                self.tracks.retain(|t| t.depth < lo || t.depth > hi);
            }
            None => self.tracks.clear(),
        }
        let removed = before.saturating_sub(self.tracks.len());
        if removed > 0 {
            self.dirty = true;
        }
        removed
    }

    /// Validates per-frame depth non-overlap and frame bounds across all tracks.
    pub fn validate(&self) -> Result<(), GraphError> {
        if self.frame_count == 0 && !self.tracks.is_empty() {
            return Err(GraphError::TopologyViolation(
                "timeline has tracks but frame_count == 0".to_owned(),
            ));
        }
        let mut by_depth: FxHashMap<u16, Vec<(u16, u16, TrackId)>> = FxHashMap::default();
        for tr in &self.tracks {
            if tr.start_frame == 0 || tr.start_frame > tr.end_frame || tr.end_frame > self.frame_count
            {
                return Err(GraphError::TopologyViolation(format!(
                    "track {} (depth {}) has invalid span {}..={} for frame_count={}",
                    tr.track_id.0, tr.depth, tr.start_frame, tr.end_frame, self.frame_count
                )));
            }
            by_depth
                .entry(tr.depth)
                .or_default()
                .push((tr.start_frame, tr.end_frame, tr.track_id));
        }
        for (depth, mut spans) in by_depth {
            spans.sort_by_key(|&(s, e, id)| (s, e, id));
            for w in spans.windows(2) {
                let (s1, e1, id1) = w[0];
                let (s2, e2, id2) = w[1];
                if s2 <= e1 {
                    return Err(GraphError::TopologyViolation(format!(
                        "depth {depth} overlap between track {} ({s1}..={e1}) and track {} ({s2}..={e2})",
                        id1.0, id2.0
                    )));
                }
            }
        }
        Ok(())
    }
}

// ============================================================================
// TimelineLifter: Tag Stream -> TimelineModel
// ============================================================================

/// Single-pass deterministic DisplayList state machine lifter (`docs/spec/02` §2.1).
pub struct TimelineLifter;

#[derive(Debug, Clone)]
struct ActiveTrackBuilder {
    track_id: TrackId,
    depth: u16,
    character_id: CharacterId,
    class_name: Option<String>,
    has_image: bool,
    instance_name: Option<String>,
    start_frame: u16,
    clip_depth: Option<u16>,
    replaced_from_track_id: Option<TrackId>,
    clip_actions: Vec<CodeUri>,
    raw_clip_actions: Option<ClipActions>,
    keyframes: Vec<TrackKeyframe>,
    // Effective active state (for Flash Replace attribute inheritance & Move name overrides)
    eff_name: Option<String>,
    eff_matrix: Matrix2D,
    eff_cxform: ColorTransform,
    eff_ratio: Option<u16>,
    eff_filters: Option<Vec<FilterSpec>>,
    eff_blend: Option<BlendModeSpec>,
    eff_cache: Option<bool>,
    eff_visible: Option<bool>,
    eff_bg: Option<Rgba>,
}

impl ActiveTrackBuilder {
    fn into_track(mut self, end_frame: u16) -> TimelineTrack {
        self.keyframes.sort_by_key(|k| k.frame);
        let motion_segments = compact_motion_segments(&self.keyframes);
        TimelineTrack {
            track_id: self.track_id,
            depth: self.depth,
            character_id: self.character_id,
            class_name: self.class_name,
            has_image: self.has_image,
            instance_name: self.instance_name,
            start_frame: self.start_frame,
            end_frame: end_frame.max(self.start_frame),
            clip_depth: self.clip_depth,
            replaced_from_track_id: self.replaced_from_track_id,
            clip_actions: self.clip_actions,
            raw_clip_actions: self.raw_clip_actions,
            keyframes: self.keyframes,
            motion_segments,
        }
    }
}

struct NormalizedPlace {
    is_move: bool,
    depth: u16,
    character_id: Option<CharacterId>,
    class_name: Option<String>,
    has_image: bool,
    matrix: Option<Matrix2D>,
    color_transform: Option<ColorTransform>,
    ratio: Option<u16>,
    name: Option<String>,
    clip_depth: Option<u16>,
    filters: Option<Vec<FilterSpec>>,
    blend_mode: Option<BlendModeSpec>,
    cache_as_bitmap: Option<bool>,
    visible: Option<bool>,
    background_color: Option<Rgba>,
    clip_actions: Option<ClipActions>,
}

impl TimelineLifter {
    /// Lifts the root stage timeline (`CharacterId::STAGE`) of `container`.
    pub fn lift_stage(container: &SwfContainer, movie_alias: &str) -> TimelineModel {
        let codepage = container.detect_legacy_codepage();
        Self::lift_stage_with_codepage(container, movie_alias, codepage)
    }

    /// Lifts the root stage timeline (`CharacterId::STAGE`) using a pre-detected [`SwfCodepage`].
    pub fn lift_stage_with_codepage(
        container: &SwfContainer,
        movie_alias: &str,
        codepage: SwfCodepage,
    ) -> TimelineModel {
        Self::lift_tags_with_codepage(
            CharacterId::STAGE,
            container.header.frame_count,
            &container.tags,
            movie_alias,
            container.header.version,
            codepage,
        )
    }

    /// Lifts a `DefineSprite` timeline.
    pub fn lift_sprite(sprite: &DefineSpriteTag, movie_alias: &str) -> TimelineModel {
        Self::lift_tags(sprite.id, sprite.frame_count, &sprite.sub_tags, movie_alias)
    }

    /// Lifts a `DefineSprite` timeline honoring legacy local codepage strings in SWF `<= 5`.
    pub fn lift_sprite_with_codepage(
        sprite: &DefineSpriteTag,
        movie_alias: &str,
        swf_version: u8,
        codepage: SwfCodepage,
    ) -> TimelineModel {
        Self::lift_tags_with_codepage(
            sprite.id,
            sprite.frame_count,
            &sprite.sub_tags,
            movie_alias,
            swf_version,
            codepage,
        )
    }

    /// Lifts any tag stream (`root` or `DefineSprite.sub_tags`) into a [`TimelineModel`].
    pub fn lift_tags(
        owner: CharacterId,
        declared_frame_count: u16,
        tags: &[TagSlot],
        movie_alias: &str,
    ) -> TimelineModel {
        Self::lift_tags_with_codepage(
            owner,
            declared_frame_count,
            tags,
            movie_alias,
            8,
            SwfCodepage::Utf8,
        )
    }

    /// Lifts any tag stream (`root` or `DefineSprite.sub_tags`) with explicit SWF version & codepage.
    pub fn lift_tags_with_codepage(
        owner: CharacterId,
        declared_frame_count: u16,
        tags: &[TagSlot],
        movie_alias: &str,
        swf_version: u8,
        codepage: SwfCodepage,
    ) -> TimelineModel {
        let mut current_frame: u16 = 1;
        let mut frame_action_idx: u32 = 0;
        let mut show_frames_seen: u16 = 0;
        let mut next_track_id: u32 = 1;

        let mut active: BTreeMap<u16, ActiveTrackBuilder> = BTreeMap::new();
        let mut completed: Vec<TimelineTrack> = Vec::new();
        let mut labels: Vec<FrameLabelEntry> = Vec::new();
        let mut frame_scripts: Vec<FrameScriptBinding> = Vec::new();
        let mut passthrough_frame_tags: Vec<PassthroughFrameTag> = Vec::new();
        let mut used_clip_targets: FxHashSet<As2Target> = FxHashSet::default();

        for slot in tags {
            if slot.code == tag_code::END {
                break;
            }
            let TagPayload::Parsed(ref typed) = slot.payload else {
                // Keep opaque frame-level tags (StartSound, SoundStreamBlock, VideoFrame, Tag 253)
                if is_frame_passthrough_code(slot.code) {
                    passthrough_frame_tags.push(PassthroughFrameTag {
                        frame: current_frame,
                        slot: slot.clone(),
                    });
                }
                continue;
            };

            match &**typed {
                TypedTag::PlaceObject(p) => {
                    let norm = NormalizedPlace {
                        is_move: false,
                        depth: p.depth,
                        character_id: Some(p.character_id),
                        class_name: None,
                        has_image: false,
                        matrix: Some(p.matrix),
                        color_transform: p.color_transform,
                        ratio: None,
                        name: None,
                        clip_depth: None,
                        filters: None,
                        blend_mode: None,
                        cache_as_bitmap: None,
                        visible: None,
                        background_color: None,
                        clip_actions: None,
                    };
                    apply_place_event(
                        owner,
                        movie_alias,
                        current_frame,
                        norm,
                        &mut next_track_id,
                        &mut active,
                        &mut completed,
                        &mut used_clip_targets,
                    );
                }
                TypedTag::PlaceObject2(p) => {
                    let norm = NormalizedPlace {
                        is_move: p.is_move,
                        depth: p.depth,
                        character_id: p.character_id,
                        class_name: None,
                        has_image: false,
                        matrix: p.matrix,
                        color_transform: p.color_transform,
                        ratio: p.ratio,
                        name: p
                            .name
                            .as_ref()
                            .map(|s| decode_tl_str(s, swf_version, codepage)),
                        clip_depth: p.clip_depth,
                        filters: None,
                        blend_mode: None,
                        cache_as_bitmap: None,
                        visible: None,
                        background_color: None,
                        clip_actions: p.clip_actions.clone(),
                    };
                    apply_place_event(
                        owner,
                        movie_alias,
                        current_frame,
                        norm,
                        &mut next_track_id,
                        &mut active,
                        &mut completed,
                        &mut used_clip_targets,
                    );
                }
                TypedTag::PlaceObject3(p)
                | TypedTag::PlaceObject4(afdec_swf::tag::PlaceObject4Tag { base: p, .. }) => {
                    let norm = NormalizedPlace {
                        is_move: p.is_move,
                        depth: p.depth,
                        character_id: p.character_id,
                        class_name: p
                            .class_name
                            .as_ref()
                            .map(|s| decode_tl_str(s, swf_version, codepage)),
                        has_image: p.has_image,
                        matrix: p.matrix,
                        color_transform: p.color_transform,
                        ratio: p.ratio,
                        name: p
                            .name
                            .as_ref()
                            .map(|s| decode_tl_str(s, swf_version, codepage)),
                        clip_depth: p.clip_depth,
                        filters: p
                            .surface_filter_list
                            .as_ref()
                            .map(|fl| fl.iter().map(FilterSpec::from).collect()),
                        blend_mode: p.blend_mode.map(BlendModeSpec::from),
                        cache_as_bitmap: p.bitmap_cache.map(|v| v != 0),
                        visible: p.visible.map(|v| v != 0),
                        background_color: p.background_color,
                        clip_actions: p.clip_actions.clone(),
                    };
                    apply_place_event(
                        owner,
                        movie_alias,
                        current_frame,
                        norm,
                        &mut next_track_id,
                        &mut active,
                        &mut completed,
                        &mut used_clip_targets,
                    );
                }
                TypedTag::RemoveObject(r) => {
                    if let Some(prev) = active.remove(&r.depth) {
                        if prev.start_frame < current_frame {
                            completed.push(prev.into_track(current_frame - 1));
                        }
                    }
                }
                TypedTag::RemoveObject2(r) => {
                    if let Some(prev) = active.remove(&r.depth) {
                        if prev.start_frame < current_frame {
                            completed.push(prev.into_track(current_frame - 1));
                        }
                    }
                }
                TypedTag::FrameLabel(fl) => {
                    labels.push(FrameLabelEntry {
                        frame: current_frame,
                        name: decode_tl_str(&fl.name, swf_version, codepage),
                        is_anchor: fl.is_anchor,
                    });
                }
                TypedTag::DoAction(_) => {
                    let target = if owner.is_stage() {
                        As2Target::RootFrameAction {
                            frame: current_frame,
                            action_index: frame_action_idx,
                        }
                    } else {
                        As2Target::SymbolFrameAction {
                            symbol: owner,
                            frame: current_frame,
                            action_index: frame_action_idx,
                        }
                    };
                    frame_scripts.push(FrameScriptBinding {
                        frame: current_frame,
                        action_index: frame_action_idx,
                        uri: CodeUri::as2(movie_alias, target),
                        tag_slot: Some(slot.slot_id),
                    });
                    frame_action_idx = frame_action_idx.saturating_add(1);
                    passthrough_frame_tags.push(PassthroughFrameTag {
                        frame: current_frame,
                        slot: slot.clone(),
                    });
                }
                TypedTag::ShowFrame => {
                    show_frames_seen = show_frames_seen.saturating_add(1);
                    current_frame = current_frame.saturating_add(1);
                    frame_action_idx = 0;
                }
                TypedTag::SetTabIndex(_) => {
                    passthrough_frame_tags.push(PassthroughFrameTag {
                        frame: current_frame,
                        slot: slot.clone(),
                    });
                }
                _ => {}
            }
        }

        let total_frames = if show_frames_seen > 0 {
            show_frames_seen
        } else {
            declared_frame_count
        };

        if show_frames_seen > 0 || total_frames == 0 {
            labels.retain(|l| l.frame <= total_frames);
            passthrough_frame_tags.retain(|p| p.frame <= total_frames);
        }

        for (_, builder) in active {
            if (show_frames_seen > 0 || total_frames == 0) && builder.start_frame > total_frames {
                continue;
            }
            let end_f = total_frames.max(builder.start_frame);
            completed.push(builder.into_track(end_f));
        }

        completed.sort_by_key(|t| (t.start_frame, t.depth, t.track_id));

        TimelineModel {
            owner,
            frame_count: total_frames,
            labels,
            tracks: completed,
            frame_scripts,
            passthrough_frame_tags,
            dirty: false,
        }
    }
}

fn decode_tl_str(s: &SwfString, swf_version: u8, codepage: SwfCodepage) -> String {
    let bytes = s.raw_bytes();
    if swf_version <= 5 {
        codepage.decode_display(bytes)
    } else {
        match std::str::from_utf8(bytes) {
            Ok(utf8) => utf8.to_owned(),
            Err(_) => codepage.decode_display(bytes),
        }
    }
}

fn encode_tl_str(s: &str, swf_version: u8, codepage: SwfCodepage) -> SwfString {
    if swf_version <= 5 {
        SwfString::encode_for_codepage(s, codepage)
    } else {
        SwfString::from_utf8(s)
    }
}

fn unique_tl_clip_target(
    owner: CharacterId,
    depth: u16,
    base_event: String,
    used: &mut FxHashSet<As2Target>,
) -> As2Target {
    let make = |ev: String| {
        if owner.is_stage() {
            As2Target::RootClipEvent { depth, event: ev }
        } else {
            As2Target::SymbolClipEvent {
                symbol: owner,
                depth,
                event: ev,
            }
        }
    };
    let candidate = make(base_event.clone());
    if used.insert(candidate.clone()) {
        return candidate;
    }
    let mut suffix = 1u32;
    loop {
        let alt = make(format!("{base_event}_{suffix}"));
        if used.insert(alt.clone()) {
            return alt;
        }
        suffix += 1;
    }
}

fn lerp_matrix2d(m0: Matrix2D, m1: Matrix2D, t: f64) -> Matrix2D {
    let lerp_f16 = |a: Fixed16, b: Fixed16| -> Fixed16 {
        let v = f64::from(a.0) + (f64::from(b.0) - f64::from(a.0)) * t;
        Fixed16(v.round().clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32)
    };
    let lerp_tw = |a: afdec_core::Twips, b: afdec_core::Twips| -> afdec_core::Twips {
        let v = f64::from(a.0) + (f64::from(b.0) - f64::from(a.0)) * t;
        afdec_core::Twips(v.round().clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32)
    };
    Matrix2D {
        a: lerp_f16(m0.a, m1.a),
        b: lerp_f16(m0.b, m1.b),
        c: lerp_f16(m0.c, m1.c),
        d: lerp_f16(m0.d, m1.d),
        tx: lerp_tw(m0.tx, m1.tx),
        ty: lerp_tw(m0.ty, m1.ty),
    }
}

fn lerp_color_transform(c0: ColorTransform, c1: ColorTransform, t: f64) -> ColorTransform {
    let lerp_i16 = |a: i16, b: i16| -> i16 {
        let v = f64::from(a) + (f64::from(b) - f64::from(a)) * t;
        v.round().clamp(f64::from(i16::MIN), f64::from(i16::MAX)) as i16
    };
    ColorTransform {
        r_mult: lerp_i16(c0.r_mult, c1.r_mult),
        g_mult: lerp_i16(c0.g_mult, c1.g_mult),
        b_mult: lerp_i16(c0.b_mult, c1.b_mult),
        a_mult: lerp_i16(c0.a_mult, c1.a_mult),
        r_add: lerp_i16(c0.r_add, c1.r_add),
        g_add: lerp_i16(c0.g_add, c1.g_add),
        b_add: lerp_i16(c0.b_add, c1.b_add),
        a_add: lerp_i16(c0.a_add, c1.a_add),
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_place_event(
    owner: CharacterId,
    movie_alias: &str,
    frame: u16,
    p: NormalizedPlace,
    next_track_id: &mut u32,
    active: &mut BTreeMap<u16, ActiveTrackBuilder>,
    completed: &mut Vec<TimelineTrack>,
    used_clip_targets: &mut FxHashSet<As2Target>,
) {
    let mut build_clip_uris = |ca: &Option<ClipActions>| -> Vec<CodeUri> {
        let Some(ref actions) = ca else {
            return Vec::new();
        };
        actions
            .records
            .iter()
            .map(|rec| {
                let ev = clip_event::format_uri_event(rec.event_flags, rec.key_code);
                let target = unique_tl_clip_target(owner, p.depth, ev, used_clip_targets);
                CodeUri::as2(movie_alias, target)
            })
            .collect()
    };

    match (p.character_id, p.is_move) {
        // 1. Place (new instance): has_character && !is_move
        (Some(char_id), false) => {
            if let Some(prev) = active.remove(&p.depth) {
                if prev.start_frame < frame {
                    completed.push(prev.into_track(frame - 1));
                }
            }
            let tid = TrackId(*next_track_id);
            *next_track_id = next_track_id.saturating_add(1);

            let eff_matrix = p.matrix.unwrap_or(Matrix2D::IDENTITY);
            let eff_cxform = p.color_transform.unwrap_or(ColorTransform::IDENTITY);
            let init_kf = TrackKeyframe {
                frame,
                matrix: p.matrix,
                color_transform: p.color_transform,
                ratio: p.ratio,
                filters: p.filters.clone(),
                blend_mode: p.blend_mode,
                cache_as_bitmap: p.cache_as_bitmap,
                visible: p.visible,
                background_color: p.background_color,
                name_override: None,
            };
            let clip_uris = build_clip_uris(&p.clip_actions);
            let init_name = p.name;
            active.insert(
                p.depth,
                ActiveTrackBuilder {
                    track_id: tid,
                    depth: p.depth,
                    character_id: char_id,
                    class_name: p.class_name,
                    has_image: p.has_image,
                    instance_name: init_name.clone(),
                    start_frame: frame,
                    clip_depth: p.clip_depth,
                    replaced_from_track_id: None,
                    clip_actions: clip_uris,
                    raw_clip_actions: p.clip_actions,
                    keyframes: vec![init_kf],
                    eff_name: init_name,
                    eff_matrix,
                    eff_cxform,
                    eff_ratio: p.ratio,
                    eff_filters: p.filters,
                    eff_blend: p.blend_mode,
                    eff_cache: p.cache_as_bitmap,
                    eff_visible: p.visible,
                    eff_bg: p.background_color,
                },
            );
        }
        // 2. Replace (swap character at occupied depth, inheriting unspecified display attributes!)
        (Some(char_id), true) => {
            let prev_opt = active.remove(&p.depth);
            let tid = TrackId(*next_track_id);
            *next_track_id = next_track_id.saturating_add(1);

            let (
                replaced_from,
                inherited_name,
                inherited_clip_depth,
                eff_matrix,
                eff_cxform,
                eff_ratio,
                eff_filters,
                eff_blend,
                eff_cache,
                eff_visible,
                eff_bg,
            ) = if let Some(prev) = prev_opt {
                let prev_tid = prev.track_id;
                let inh_name = prev.eff_name.clone();
                let inh_clip = prev.clip_depth;
                let inh_m = prev.eff_matrix;
                let inh_c = prev.eff_cxform;
                let inh_r = prev.eff_ratio;
                let inh_f = prev.eff_filters.clone();
                let inh_b = prev.eff_blend;
                let inh_cb = prev.eff_cache;
                let inh_v = prev.eff_visible;
                let inh_bg = prev.eff_bg;
                if prev.start_frame < frame {
                    completed.push(prev.into_track(frame - 1));
                }
                (
                    Some(prev_tid),
                    inh_name,
                    inh_clip,
                    p.matrix.unwrap_or(inh_m),
                    p.color_transform.unwrap_or(inh_c),
                    p.ratio.or(inh_r),
                    p.filters.clone().or(inh_f),
                    p.blend_mode.or(inh_b),
                    p.cache_as_bitmap.or(inh_cb),
                    p.visible.or(inh_v),
                    p.background_color.or(inh_bg),
                )
            } else {
                (
                    None,
                    None,
                    None,
                    p.matrix.unwrap_or(Matrix2D::IDENTITY),
                    p.color_transform.unwrap_or(ColorTransform::IDENTITY),
                    p.ratio,
                    p.filters.clone(),
                    p.blend_mode,
                    p.cache_as_bitmap,
                    p.visible,
                    p.background_color,
                )
            };

            let init_kf = TrackKeyframe {
                frame,
                matrix: Some(eff_matrix),
                color_transform: if eff_cxform != ColorTransform::IDENTITY
                    || p.color_transform.is_some()
                {
                    Some(eff_cxform)
                } else {
                    None
                },
                ratio: eff_ratio,
                filters: eff_filters.clone(),
                blend_mode: eff_blend,
                cache_as_bitmap: eff_cache,
                visible: eff_visible,
                background_color: eff_bg,
                name_override: None,
            };
            let clip_uris = build_clip_uris(&p.clip_actions);
            let start_name = p.name.or(inherited_name);
            active.insert(
                p.depth,
                ActiveTrackBuilder {
                    track_id: tid,
                    depth: p.depth,
                    character_id: char_id,
                    class_name: p.class_name,
                    has_image: p.has_image,
                    instance_name: start_name.clone(),
                    start_frame: frame,
                    clip_depth: p.clip_depth.or(inherited_clip_depth),
                    replaced_from_track_id: replaced_from,
                    clip_actions: clip_uris,
                    raw_clip_actions: p.clip_actions,
                    keyframes: vec![init_kf],
                    eff_name: start_name,
                    eff_matrix,
                    eff_cxform,
                    eff_ratio,
                    eff_filters,
                    eff_blend,
                    eff_cache,
                    eff_visible,
                    eff_bg,
                },
            );
        }
        // 3. Move (property delta on active depth): !has_character && is_move
        (None, true) => {
            if let Some(builder) = active.get_mut(&p.depth) {
                if let Some(m) = p.matrix {
                    builder.eff_matrix = m;
                }
                if let Some(c) = p.color_transform {
                    builder.eff_cxform = c;
                }
                if let Some(r) = p.ratio {
                    builder.eff_ratio = Some(r);
                }
                if let Some(ref fl) = p.filters {
                    builder.eff_filters = Some(fl.clone());
                }
                if let Some(bm) = p.blend_mode {
                    builder.eff_blend = Some(bm);
                }
                if let Some(cb) = p.cache_as_bitmap {
                    builder.eff_cache = Some(cb);
                }
                if let Some(vis) = p.visible {
                    builder.eff_visible = Some(vis);
                }
                if let Some(bg) = p.background_color {
                    builder.eff_bg = Some(bg);
                }
                let name_override = if let Some(ref n) = p.name {
                    if builder.eff_name.as_deref() != Some(n.as_str()) {
                        builder.eff_name = Some(n.clone());
                        Some(n.clone())
                    } else {
                        None
                    }
                } else {
                    None
                };

                let delta = TrackKeyframe {
                    frame,
                    matrix: p.matrix,
                    color_transform: p.color_transform,
                    ratio: p.ratio,
                    filters: p.filters,
                    blend_mode: p.blend_mode,
                    cache_as_bitmap: p.cache_as_bitmap,
                    visible: p.visible,
                    background_color: p.background_color,
                    name_override,
                };
                if let Some(last) = builder.keyframes.last_mut() {
                    if last.frame == frame {
                        last.merge_delta(&delta);
                        return;
                    }
                }
                builder.keyframes.push(delta);
            }
        }
        // Edge case: PlaceObject3/4 with class_name only (no character_id, !is_move)
        (None, false) => {
            if p.class_name.is_some() {
                if let Some(prev) = active.remove(&p.depth) {
                    if prev.start_frame < frame {
                        completed.push(prev.into_track(frame - 1));
                    }
                }
                let tid = TrackId(*next_track_id);
                *next_track_id = next_track_id.saturating_add(1);
                let eff_matrix = p.matrix.unwrap_or(Matrix2D::IDENTITY);
                let eff_cxform = p.color_transform.unwrap_or(ColorTransform::IDENTITY);
                let init_kf = TrackKeyframe {
                    frame,
                    matrix: p.matrix,
                    color_transform: p.color_transform,
                    ratio: p.ratio,
                    filters: p.filters.clone(),
                    blend_mode: p.blend_mode,
                    cache_as_bitmap: p.cache_as_bitmap,
                    visible: p.visible,
                    background_color: p.background_color,
                    name_override: None,
                };
                let clip_uris = build_clip_uris(&p.clip_actions);
                let init_name = p.name;
                active.insert(
                    p.depth,
                    ActiveTrackBuilder {
                        track_id: tid,
                        depth: p.depth,
                        character_id: CharacterId(0),
                        class_name: p.class_name,
                        has_image: p.has_image,
                        instance_name: init_name.clone(),
                        start_frame: frame,
                        clip_depth: p.clip_depth,
                        replaced_from_track_id: None,
                        clip_actions: clip_uris,
                        raw_clip_actions: p.clip_actions,
                        keyframes: vec![init_kf],
                        eff_name: init_name,
                        eff_matrix,
                        eff_cxform,
                        eff_ratio: p.ratio,
                        eff_filters: p.filters,
                        eff_blend: p.blend_mode,
                        eff_cache: p.cache_as_bitmap,
                        eff_visible: p.visible,
                        eff_bg: p.background_color,
                    },
                );
            }
        }
    }
}

fn is_frame_passthrough_code(code: u16) -> bool {
    matches!(
        code,
        tag_code::START_SOUND
            | tag_code::START_SOUND2
            | tag_code::SOUND_STREAM_HEAD
            | tag_code::SOUND_STREAM_HEAD2
            | tag_code::SOUND_STREAM_BLOCK
            | tag_code::VIDEO_FRAME
            | tag_code::SET_TAB_INDEX
    ) || !afdec_avm1::is_known_non_code_opaque_tag(code)
}

// ============================================================================
// MotionSegment Compaction (Linear & Quadratic Affine/Alpha Tween Detection)
// ============================================================================

#[derive(Clone, Copy)]
struct EvalSample {
    frame: u16,
    matrix: Matrix2D,
    alpha: f64,
    discrete_change: bool,
}

fn compact_motion_segments(keyframes: &[TrackKeyframe]) -> Vec<MotionSegment> {
    if keyframes.len() < 3 {
        return Vec::new();
    }

    let mut samples = Vec::with_capacity(keyframes.len());
    let mut cur_matrix = Matrix2D::IDENTITY;
    let mut cur_cx = ColorTransform::IDENTITY;
    let mut cur_filters: Option<&[FilterSpec]> = None;
    let mut cur_blend: Option<BlendModeSpec> = None;
    let mut cur_visible: Option<bool> = None;

    for (idx, kf) in keyframes.iter().enumerate() {
        let mut discrete = false;
        if let Some(m) = kf.matrix {
            cur_matrix = m;
        }
        if let Some(c) = kf.color_transform {
            cur_cx = c;
        }
        if let Some(ref f) = kf.filters {
            if idx > 0 && cur_filters != Some(f.as_slice()) {
                discrete = true;
            }
            cur_filters = Some(f.as_slice());
        }
        if let Some(b) = kf.blend_mode {
            if idx > 0 && cur_blend != Some(b) {
                discrete = true;
            }
            cur_blend = Some(b);
        }
        if let Some(v) = kf.visible {
            if idx > 0 && cur_visible != Some(v) {
                discrete = true;
            }
            cur_visible = Some(v);
        }
        let alpha = (f64::from(cur_cx.a_mult) / 256.0 + f64::from(cur_cx.a_add) / 255.0).clamp(0.0, 1.0);
        samples.push(EvalSample {
            frame: kf.frame,
            matrix: cur_matrix,
            alpha,
            discrete_change: discrete,
        });
    }

    let mut segments = Vec::new();
    let mut i = 0usize;
    while i + 2 < samples.len() {
        let mut best_j = i;
        let mut best_kind = MotionInterpolation::Linear;

        // Extend `j` greedily as far as Linear or Quadratic fit stays within spec tolerances:
        // <= 1.0 twip translation residual, <= 1e-3 matrix linear residual, <= 0.01 alpha residual.
        for j in (i + 2)..samples.len() {
            if samples[j].discrete_change {
                break;
            }
            let slice = &samples[i..=j];
            if slice.first().map(|s| s.frame) == slice.last().map(|s| s.frame) {
                continue;
            }
            if fits_linear(slice) {
                best_j = j;
                best_kind = MotionInterpolation::Linear;
            } else if fits_quadratic(slice) {
                best_j = j;
                best_kind = MotionInterpolation::Quadratic;
            } else {
                break;
            }
        }

        if best_j >= i + 2 {
            let first = samples[i];
            let last = samples[best_j];
            let mid = (best_kind == MotionInterpolation::Quadratic)
                .then(|| samples[(i + best_j) / 2]);
            let kind_label = match best_kind {
                MotionInterpolation::Linear => "linear",
                MotionInterpolation::Quadratic => "quadratic",
            };
            let summary = format!(
                "frames {}..={} ({kind_label}, {} kfs): x {:.1} -> {:.1} px, y {:.1} -> {:.1} px, alpha {:.2} -> {:.2}",
                first.frame,
                last.frame,
                best_j - i + 1,
                first.matrix.tx.to_px_f64(),
                last.matrix.tx.to_px_f64(),
                first.matrix.ty.to_px_f64(),
                last.matrix.ty.to_px_f64(),
                first.alpha,
                last.alpha,
            );
            segments.push(MotionSegment {
                start_frame: first.frame,
                end_frame: last.frame,
                keyframe_count: (best_j - i + 1) as u16,
                kind: best_kind,
                start_matrix: first.matrix,
                end_matrix: last.matrix,
                mid_matrix: mid.map(|m| m.matrix),
                start_alpha: first.alpha as f32,
                end_alpha: last.alpha as f32,
                mid_alpha: mid.map(|m| m.alpha as f32),
                summary,
            });
            i = best_j + 1;
        } else {
            i += 1;
        }
    }

    segments
}

fn fits_linear(slice: &[EvalSample]) -> bool {
    let first = slice[0];
    let last = slice[slice.len() - 1];
    let span = f64::from(last.frame.saturating_sub(first.frame));
    if span <= 0.0 {
        return false;
    }
    let mut any_motion = false;
    for s in &slice[1..slice.len() - 1] {
        let t = f64::from(s.frame.saturating_sub(first.frame)) / span;
        let lerp = |a: f64, b: f64| a + (b - a) * t;
        if (f64::from(s.matrix.tx.0) - lerp(f64::from(first.matrix.tx.0), f64::from(last.matrix.tx.0))).abs()
            > 1.0
        {
            return false;
        }
        if (f64::from(s.matrix.ty.0) - lerp(f64::from(first.matrix.ty.0), f64::from(last.matrix.ty.0))).abs()
            > 1.0
        {
            return false;
        }
        if (s.matrix.a.to_f64() - lerp(first.matrix.a.to_f64(), last.matrix.a.to_f64())).abs() > 1e-3
            || (s.matrix.b.to_f64() - lerp(first.matrix.b.to_f64(), last.matrix.b.to_f64())).abs() > 1e-3
            || (s.matrix.c.to_f64() - lerp(first.matrix.c.to_f64(), last.matrix.c.to_f64())).abs() > 1e-3
            || (s.matrix.d.to_f64() - lerp(first.matrix.d.to_f64(), last.matrix.d.to_f64())).abs() > 1e-3
        {
            return false;
        }
        if (s.alpha - lerp(first.alpha, last.alpha)).abs() > 0.01 {
            return false;
        }
    }
    if first.matrix != last.matrix || (first.alpha - last.alpha).abs() > 1e-4 {
        any_motion = true;
    }
    any_motion
}

fn fits_quadratic(slice: &[EvalSample]) -> bool {
    let first = slice[0];
    let mid = slice[slice.len() / 2];
    let last = slice[slice.len() - 1];
    let x0 = f64::from(first.frame);
    let x1 = f64::from(mid.frame);
    let x2 = f64::from(last.frame);
    let d0 = (x0 - x1) * (x0 - x2);
    let d1 = (x1 - x0) * (x1 - x2);
    let d2 = (x2 - x0) * (x2 - x1);
    if d0.abs() < 1e-6 || d1.abs() < 1e-6 || d2.abs() < 1e-6 {
        return false;
    }
    let eval_quad = |y0: f64, y1: f64, y2: f64, x: f64| -> f64 {
        y0 * ((x - x1) * (x - x2)) / d0
            + y1 * ((x - x0) * (x - x2)) / d1
            + y2 * ((x - x0) * (x - x1)) / d2
    };

    for s in &slice[1..slice.len() - 1] {
        let x = f64::from(s.frame);
        let q_tx = eval_quad(
            f64::from(first.matrix.tx.0),
            f64::from(mid.matrix.tx.0),
            f64::from(last.matrix.tx.0),
            x,
        );
        let q_ty = eval_quad(
            f64::from(first.matrix.ty.0),
            f64::from(mid.matrix.ty.0),
            f64::from(last.matrix.ty.0),
            x,
        );
        if (f64::from(s.matrix.tx.0) - q_tx).abs() > 1.0
            || (f64::from(s.matrix.ty.0) - q_ty).abs() > 1.0
        {
            return false;
        }
        let q_a = eval_quad(first.matrix.a.to_f64(), mid.matrix.a.to_f64(), last.matrix.a.to_f64(), x);
        let q_b = eval_quad(first.matrix.b.to_f64(), mid.matrix.b.to_f64(), last.matrix.b.to_f64(), x);
        let q_c = eval_quad(first.matrix.c.to_f64(), mid.matrix.c.to_f64(), last.matrix.c.to_f64(), x);
        let q_d = eval_quad(first.matrix.d.to_f64(), mid.matrix.d.to_f64(), last.matrix.d.to_f64(), x);
        if (s.matrix.a.to_f64() - q_a).abs() > 1e-3
            || (s.matrix.b.to_f64() - q_b).abs() > 1e-3
            || (s.matrix.c.to_f64() - q_c).abs() > 1e-3
            || (s.matrix.d.to_f64() - q_d).abs() > 1e-3
        {
            return false;
        }
        let q_alpha = eval_quad(first.alpha, mid.alpha, last.alpha, x);
        if (s.alpha - q_alpha).abs() > 0.01 {
            return false;
        }
    }
    true
}

// ============================================================================
// TimelineLowerer: Dirty TimelineModel -> Minimal PlaceObject2/3 + RemoveObject2 Stream
// ============================================================================

/// Compiles a modified (`dirty == true`) [`TimelineModel`] back into a minimal, depth-conflict-free
/// SWF tag stream while keeping untouched timelines (`dirty == false`) 100% verbatim.
pub struct TimelineLowerer;

#[derive(Clone)]
struct LoweredDepthState {
    track_id: TrackId,
    end_frame: u16,
    instance_name: Option<String>,
    clip_depth: Option<u16>,
    has_clip_actions: bool,
    matrix: Matrix2D,
    color_transform: ColorTransform,
    ratio: Option<u16>,
    filters: Option<Vec<FilterSpec>>,
    blend_mode: Option<BlendModeSpec>,
    cache_as_bitmap: Option<bool>,
    visible: Option<bool>,
    background_color: Option<Rgba>,
}

impl TimelineLowerer {
    /// Lowers `timeline` back into `container` iff `timeline.dirty == true`.
    ///
    /// Returns `Ok(false)` immediately without touching `container` when `!timeline.dirty`.
    pub fn lower_into_container(
        container: &mut SwfContainer,
        timeline: &TimelineModel,
    ) -> Result<bool, GraphError> {
        if !timeline.dirty {
            return Ok(false);
        }
        timeline.validate()?;

        let mut needs_place3_version = false;
        let swf_version = container.header.version;
        let codepage = container.detect_legacy_codepage();

        if timeline.owner.is_stage() {
            let new_tags = build_lowered_root_tags(
                container,
                timeline,
                swf_version,
                codepage,
                &mut needs_place3_version,
            )?;
            container.tags = new_tags;
            container.header.frame_count = timeline.frame_count;
            if needs_place3_version && container.header.version < 8 {
                container.header.version = 8;
            }
        } else {
            let sprite = container.sprite_mut(timeline.owner).ok_or_else(|| {
                GraphError::InvalidOperation(format!(
                    "DefineSprite({}) not found in container",
                    timeline.owner.0
                ))
            })?;
            let new_sub = build_lowered_sprite_tags(
                sprite,
                timeline,
                swf_version,
                codepage,
                &mut needs_place3_version,
            )?;
            sprite.sub_tags = new_sub;
            sprite.frame_count = timeline.frame_count;
            sprite.sub_tags_dirty = true;
            container.mark_sprite_dirty(timeline.owner);
            if needs_place3_version && container.header.version < 8 {
                container.header.version = 8;
            }
        }

        Ok(true)
    }
}

fn is_display_or_frame_marker(code: u16) -> bool {
    matches!(
        code,
        tag_code::PLACE_OBJECT
            | tag_code::PLACE_OBJECT2
            | tag_code::PLACE_OBJECT3
            | tag_code::PLACE_OBJECT4
            | tag_code::REMOVE_OBJECT
            | tag_code::REMOVE_OBJECT2
            | tag_code::FRAME_LABEL
            | tag_code::SHOW_FRAME
            | tag_code::END
    )
}

fn sync_scene_and_frame_label_tag(
    slot: &mut TagSlot,
    timeline: &TimelineModel,
    swf_version: u8,
    codepage: SwfCodepage,
) {
    if slot.code != tag_code::DEFINE_SCENE_AND_FRAME_LABEL_DATA {
        return;
    }
    if let TagPayload::Parsed(ref mut typed) = slot.payload {
        if let TypedTag::DefineSceneAndFrameLabelData(ref mut sd) = std::sync::Arc::make_mut(typed) {
            let max_f0 = u32::from(timeline.frame_count.saturating_sub(1));
            for sc in &mut sd.scenes {
                if sc.frame_offset > max_f0 {
                    sc.frame_offset = max_f0;
                }
            }
            sd.frame_labels = timeline
                .labels
                .iter()
                .filter(|l| !l.is_anchor)
                .map(|l| SceneFrameLabelRecord {
                    frame_num: u32::from(l.frame.saturating_sub(1)),
                    label: encode_tl_str(&l.name, swf_version, codepage),
                })
                .collect();
            slot.dirty = true;
            slot.origin = None;
        }
    }
}

fn is_standalone_post_display_tag(s: &TagSlot) -> bool {
    s.cluster_id.is_none()
        && (s.code == tag_code::DO_ACTION
            || afdec_avm1::is_unknown_opaque_code_tag(s)
            || matches!(
                s.code,
                tag_code::START_SOUND
                    | tag_code::START_SOUND2
                    | tag_code::SOUND_STREAM_BLOCK
                    | tag_code::VIDEO_FRAME
                    | tag_code::SET_TAB_INDEX
            ))
}

fn has_clustered_display_or_frame_markers(tags: &[TagSlot]) -> bool {
    tags.iter()
        .any(|t| t.cluster_id.is_some() && is_display_or_frame_marker(t.code))
}

fn build_lowered_root_tags(
    container: &SwfContainer,
    timeline: &TimelineModel,
    swf_version: u8,
    codepage: SwfCodepage,
    needs_place3_version: &mut bool,
) -> Result<Vec<TagSlot>, GraphError> {
    if has_clustered_display_or_frame_markers(&container.tags) {
        return build_cluster_preserving_tags(
            &container.tags,
            true,
            timeline,
            swf_version,
            codepage,
            needs_place3_version,
        );
    }
    let mut next_sid = container
        .tags
        .iter()
        .map(|t| t.slot_id.0)
        .max()
        .unwrap_or(0)
        .saturating_add(1);

    // Compute earliest frame each CharacterId is needed by any track on the new timeline.
    let mut earliest_needed: FxHashMap<CharacterId, u16> = FxHashMap::default();
    for tr in &timeline.tracks {
        if !tr.character_id.is_stage() {
            earliest_needed
                .entry(tr.character_id)
                .and_modify(|f| *f = (*f).min(tr.start_frame))
                .or_insert(tr.start_frame);
        }
    }

    // Partition existing non-display root tags by original 1-based frame, hoisting any Define* tag
    // (and its transitive dependencies!) earlier if a track now references it on an earlier frame,
    // while strictly preserving monotonic original tag indices within every frame bucket!
    let mut pre_frame_global: Vec<TagSlot> = Vec::new();
    let mut indexed_non_display: BTreeMap<u16, Vec<(usize, TagSlot)>> = BTreeMap::new();
    let mut cur_frame = 1u16;

    // Preserve untouched non-display tags (Define*, ExportAssets, SymbolClass, DoABC*, DoAction, Tag 253, etc.).
    for (orig_idx, slot) in container.tags.iter().enumerate() {
        if slot.code == tag_code::END {
            break;
        }
        if slot.code == tag_code::SHOW_FRAME {
            cur_frame = cur_frame.saturating_add(1);
            continue;
        }
        if is_display_or_frame_marker(slot.code) {
            continue;
        }
        // Global header tags always belong before frame 1 display tags.
        if slot.code == tag_code::FILE_ATTRIBUTES
            || (cur_frame == 1
                && matches!(
                    slot.code,
                    tag_code::SET_BACKGROUND_COLOR
                        | tag_code::METADATA
                        | tag_code::SCRIPT_LIMITS
                        | tag_code::ENABLE_DEBUGGER
                        | tag_code::ENABLE_DEBUGGER2
                        | tag_code::PRODUCT_INFO
                        | tag_code::PROTECT
                        | tag_code::JPEG_TABLES
                        | tag_code::DEFINE_SCENE_AND_FRAME_LABEL_DATA
                ))
        {
            pre_frame_global.push(slot.clone());
            continue;
        }

        // Drop frame-triggered actions/sounds/video packets belonging to frames truncated by
        // shrinking `frame_count`, while retaining dictionary definitions on the root timeline.
        let clamped_frames = timeline.frame_count.max(1);
        if cur_frame > clamped_frames && is_frame_trigger_tag_on_truncated_frame(slot) {
            continue;
        }
        // Determine target frame bucket: clamp to timeline.frame_count and hoist to earliest_needed if required.
        let mut target_frame = cur_frame.min(clamped_frames);
        for def_id in slot.defined_ids() {
            if let Some(&need_f) = earliest_needed.get(&def_id) {
                if need_f < target_frame {
                    target_frame = need_f;
                }
            }
        }
        indexed_non_display
            .entry(target_frame)
            .or_default()
            .push((orig_idx, slot.clone()));
    }

    // Ensure FileAttributes(69) stays at index 0 if present.
    if let Some(fa_pos) = pre_frame_global
        .iter()
        .position(|t| t.code == tag_code::FILE_ATTRIBUTES)
    {
        if fa_pos != 0 {
            let fa = pre_frame_global.remove(fa_pos);
            pre_frame_global.insert(0, fa);
        }
    }

    // Sync DefineSceneAndFrameLabelData(86) if present on root stage.
    for slot in &mut pre_frame_global {
        sync_scene_and_frame_label_tag(slot, timeline, swf_version, codepage);
    }
    for slots in indexed_non_display.values_mut() {
        for (_, slot) in slots {
            sync_scene_and_frame_label_tag(slot, timeline, swf_version, codepage);
        }
    }

    // Hoist any dependency definitions whose dependent tag was hoisted earlier (fixed point),
    // keeping each frame bucket sorted by `orig_idx` so Define-Before-Use holds both across and within frames!
    hoist_dependencies_for_define_before_use(&mut indexed_non_display);
    let mut frame_non_display: BTreeMap<u16, Vec<TagSlot>> = indexed_non_display
        .into_iter()
        .map(|(f, list)| (f, list.into_iter().map(|(_, s)| s).collect()))
        .collect();

    let mut out = pre_frame_global;
    emit_lowered_frames(
        timeline,
        swf_version,
        codepage,
        &mut frame_non_display,
        &mut next_sid,
        needs_place3_version,
        &mut out,
    );
    out.push(TagSlot::new_parsed(TagSlotId(next_sid), TypedTag::End));
    Ok(out)
}

fn is_frame_trigger_tag_on_truncated_frame(slot: &TagSlot) -> bool {
    if slot.cluster_id.is_some() {
        return false;
    }
    matches!(
        slot.code,
        tag_code::DO_ACTION
            | tag_code::START_SOUND
            | tag_code::START_SOUND2
            | tag_code::SOUND_STREAM_BLOCK
            | tag_code::VIDEO_FRAME
            | tag_code::SET_TAB_INDEX
    ) || (slot.code > 94 && slot.code != 1001 && slot.defined_ids().is_empty())
}

fn slot_companion_owner(slot: &TagSlot) -> Option<CharacterId> {
    if slot.cluster_id.is_some() {
        return None;
    }
    if let TagPayload::Parsed(ref typed) = slot.payload {
        match &**typed {
            TypedTag::DefineScalingGrid(sg) => Some(sg.character_id),
            TypedTag::DoInitAction(ia) => Some(ia.sprite_id),
            _ => None,
        }
    } else {
        None
    }
}

fn hoist_dependencies_for_define_before_use(buckets: &mut BTreeMap<u16, Vec<(usize, TagSlot)>>) {
    for _pass in 0..16 {
        let mut def_frame: FxHashMap<CharacterId, (u16, usize)> = FxHashMap::default();
        for (&f, slots) in buckets.iter() {
            for (orig_idx, s) in slots {
                for id in s.defined_ids() {
                    def_frame.insert(id, (f, *orig_idx));
                }
            }
        }
        let mut must_move: FxHashMap<CharacterId, u16> = FxHashMap::default();
        let mut must_move_clusters: FxHashMap<afdec_core::ClusterId, u16> = FxHashMap::default();
        for (&f, slots) in buckets.iter() {
            for (_, s) in slots {
                for r in s
                    .referenced_ids()
                    .into_iter()
                    .chain(s.shape_bitmap_refs().iter().copied())
                {
                    if let Some(&(df, _)) = def_frame.get(&r) {
                        if df > f {
                            must_move
                                .entry(r)
                                .and_modify(|e| *e = (*e).min(f))
                                .or_insert(f);
                        }
                    }
                }
            }
        }
        if must_move.is_empty() {
            break;
        }
        // Keep indivisible AVM1 TimelineCodeClusters together if any member must move
        for slots in buckets.values() {
            for (_, s) in slots {
                if let Some(cl_id) = s.cluster_id {
                    if let Some(tf) = s
                        .defined_ids()
                        .iter()
                        .filter_map(|id| must_move.get(id).copied())
                        .min()
                    {
                        must_move_clusters
                            .entry(cl_id)
                            .and_modify(|e| *e = (*e).min(tf))
                            .or_insert(tf);
                    }
                }
            }
        }

        let mut moved_by_frame: BTreeMap<u16, Vec<(usize, TagSlot)>> = BTreeMap::new();
        for (&cur_f, slots) in buckets.iter_mut() {
            let mut keep = Vec::with_capacity(slots.len());
            for (orig_idx, s) in slots.drain(..) {
                let def_tf = s
                    .defined_ids()
                    .iter()
                    .filter_map(|id| must_move.get(id).copied())
                    .min();
                let cluster_tf = s
                    .cluster_id
                    .and_then(|cl| must_move_clusters.get(&cl).copied());
                let companion_tf =
                    slot_companion_owner(&s).and_then(|owner| must_move.get(&owner).copied());
                let target_f = [def_tf, cluster_tf, companion_tf]
                    .into_iter()
                    .flatten()
                    .min()
                    .filter(|&tf| tf < cur_f);
                if let Some(tf) = target_f {
                    moved_by_frame.entry(tf).or_default().push((orig_idx, s));
                } else {
                    keep.push((orig_idx, s));
                }
            }
            *slots = keep;
        }
        if moved_by_frame.is_empty() {
            break;
        }
        for (tf, mut moved) in moved_by_frame {
            let entry = buckets.entry(tf).or_default();
            entry.append(&mut moved);
            entry.sort_by_key(|(orig_idx, _)| *orig_idx);
        }
    }
}

fn build_lowered_sprite_tags(
    sprite: &DefineSpriteTag,
    timeline: &TimelineModel,
    swf_version: u8,
    codepage: SwfCodepage,
    needs_place3_version: &mut bool,
) -> Result<Vec<TagSlot>, GraphError> {
    if has_clustered_display_or_frame_markers(&sprite.sub_tags) {
        return build_cluster_preserving_tags(
            &sprite.sub_tags,
            false,
            timeline,
            swf_version,
            codepage,
            needs_place3_version,
        );
    }
    let mut next_sid = sprite
        .sub_tags
        .iter()
        .map(|t| t.slot_id.0)
        .max()
        .unwrap_or(0)
        .saturating_add(1);

    let mut frame_non_display: BTreeMap<u16, Vec<TagSlot>> = BTreeMap::new();
    let mut cur_frame = 1u16;
    let clamped_frames = timeline.frame_count.max(1);
    for slot in &sprite.sub_tags {
        if slot.code == tag_code::END {
            break;
        }
        if slot.code == tag_code::SHOW_FRAME {
            cur_frame = cur_frame.saturating_add(1);
            continue;
        }
        if is_display_or_frame_marker(slot.code) {
            continue;
        }
        if cur_frame > clamped_frames && is_frame_trigger_tag_on_truncated_frame(slot) {
            continue;
        }
        let target_frame = cur_frame.min(clamped_frames);
        frame_non_display
            .entry(target_frame)
            .or_default()
            .push(slot.clone());
    }

    let mut out = Vec::new();
    emit_lowered_frames(
        timeline,
        swf_version,
        codepage,
        &mut frame_non_display,
        &mut next_sid,
        needs_place3_version,
        &mut out,
    );
    out.push(TagSlot::new_parsed(TagSlotId(next_sid), TypedTag::End));
    Ok(out)
}

fn emit_lowered_frames(
    timeline: &TimelineModel,
    swf_version: u8,
    codepage: SwfCodepage,
    frame_non_display: &mut BTreeMap<u16, Vec<TagSlot>>,
    next_sid: &mut u32,
    needs_place3_version: &mut bool,
    out: &mut Vec<TagSlot>,
) {
    let mut alloc_slot = |tag: TypedTag| -> TagSlot {
        let sid = TagSlotId(*next_sid);
        *next_sid = next_sid.saturating_add(1);
        TagSlot::new_parsed(sid, tag)
    };

    // Pre-index labels, starting tracks, and continuing keyframe deltas by frame in O(L + T + K)
    // so multi-thousand-frame lowering executes in O(F + T + K) millisecond time!
    let mut labels_by_frame: FxHashMap<u16, Vec<&FrameLabelEntry>> = FxHashMap::default();
    for lbl in &timeline.labels {
        labels_by_frame.entry(lbl.frame).or_default().push(lbl);
    }

    let mut starting_by_frame: FxHashMap<u16, BTreeMap<u16, &TimelineTrack>> = FxHashMap::default();
    let mut moves_by_frame: FxHashMap<u16, Vec<(&TimelineTrack, &TrackKeyframe)>> =
        FxHashMap::default();
    for tr in &timeline.tracks {
        starting_by_frame
            .entry(tr.start_frame)
            .or_default()
            .insert(tr.depth, tr);
        for kf in &tr.keyframes {
            if kf.frame > tr.start_frame && kf.frame <= tr.end_frame {
                moves_by_frame.entry(kf.frame).or_default().push((tr, kf));
            }
        }
    }
    for bucket in moves_by_frame.values_mut() {
        bucket.sort_by_key(|(tr, _)| tr.depth);
    }

    let empty_starting: BTreeMap<u16, &TimelineTrack> = BTreeMap::new();
    let mut depth_state: BTreeMap<u16, LoweredDepthState> = BTreeMap::new();

    for f in 1..=timeline.frame_count {
        // 1. Emit preserved non-display tags (Define*, ExportAssets, DoABC*, and any indivisible
        //    multi-slot AVM1 clusters) BEFORE display tags so Define-Before-Use and cluster
        //    contiguity always hold! Standalone DoAction / audio / video tags emit AFTER display tags.
        let mut post_display_tags = Vec::new();
        if let Some(slots) = frame_non_display.remove(&f) {
            for s in slots {
                if is_standalone_post_display_tag(&s) {
                    post_display_tags.push(s);
                } else {
                    out.push(s);
                }
            }
        }

        // 2. Emit FrameLabel(s) for frame `f`.
        if let Some(lbls) = labels_by_frame.get(&f) {
            for lbl in lbls {
                out.push(alloc_slot(TypedTag::FrameLabel(FrameLabelTag {
                    name: encode_tl_str(&lbl.name, swf_version, codepage),
                    is_anchor: lbl.is_anchor,
                })));
            }
        }

        let starting_at_f = starting_by_frame.get(&f).unwrap_or(&empty_starting);

        // 3. Process tracks that ended on `f - 1`: emit RemoveObject2 unless cleanly Replaced!
        let ended_depths: Vec<u16> = depth_state
            .iter()
            .filter_map(|(&d, st)| (st.end_frame.saturating_add(1) == f).then_some(d))
            .collect();

        let mut replaced_depths: FxHashSet<u16> = FxHashSet::default();
        for d in ended_depths {
            let can_replace = starting_at_f.get(&d).is_some_and(|new_tr| {
                let prev = &depth_state[&d];
                let init_kf = new_tr.keyframes.iter().find(|k| k.frame == f);
                let sticky_cleared = init_kf.is_some_and(|kf| {
                    (prev.filters.is_some() && kf.filters.is_none())
                        || (prev.blend_mode.is_some() && kf.blend_mode.is_none())
                        || (prev.cache_as_bitmap.is_some() && kf.cache_as_bitmap.is_none())
                        || (prev.visible.is_some() && kf.visible.is_none())
                        || (prev.background_color.is_some() && kf.background_color.is_none())
                        || (prev.ratio.is_some() && kf.ratio.is_none())
                });
                new_tr.replaced_from_track_id == Some(prev.track_id)
                    && new_tr.clip_depth == prev.clip_depth
                    && new_tr.instance_name == prev.instance_name
                    && new_tr.raw_clip_actions.is_none()
                    && !prev.has_clip_actions
                    && !sticky_cleared
            });
            if can_replace {
                replaced_depths.insert(d);
            } else {
                depth_state.remove(&d);
                out.push(alloc_slot(TypedTag::RemoveObject2(RemoveObject2Tag {
                    depth: d,
                })));
            }
        }

        // 4. Emit Place or Replace for tracks starting at frame `f`.
        for (&d, &tr) in starting_at_f {
            let init_kf_opt = tr.keyframes.iter().find(|k| k.frame == f);
            let has_explicit_init_kf = init_kf_opt.is_some();
            let init_kf = init_kf_opt.cloned().unwrap_or_else(|| TrackKeyframe::empty(f));

            let prev_opt = replaced_depths
                .contains(&d)
                .then(|| depth_state.remove(&d))
                .flatten();

            let is_replace = prev_opt.is_some();
            let eff_matrix = init_kf
                .matrix
                .unwrap_or_else(|| prev_opt.as_ref().map_or(Matrix2D::IDENTITY, |p| p.matrix));
            let eff_cx = init_kf.color_transform.unwrap_or_else(|| {
                if has_explicit_init_kf {
                    ColorTransform::IDENTITY
                } else {
                    prev_opt
                        .as_ref()
                        .map_or(ColorTransform::IDENTITY, |p| p.color_transform)
                }
            });
            let eff_ratio = if has_explicit_init_kf {
                init_kf.ratio
            } else {
                init_kf
                    .ratio
                    .or_else(|| prev_opt.as_ref().and_then(|p| p.ratio))
            };
            let eff_filters = if has_explicit_init_kf {
                init_kf.filters.clone()
            } else {
                init_kf
                    .filters
                    .clone()
                    .or_else(|| prev_opt.as_ref().and_then(|p| p.filters.clone()))
            };
            let eff_blend = if has_explicit_init_kf {
                init_kf.blend_mode
            } else {
                init_kf
                    .blend_mode
                    .or_else(|| prev_opt.as_ref().and_then(|p| p.blend_mode))
            };
            let eff_cache = if has_explicit_init_kf {
                init_kf.cache_as_bitmap
            } else {
                init_kf
                    .cache_as_bitmap
                    .or_else(|| prev_opt.as_ref().and_then(|p| p.cache_as_bitmap))
            };
            let eff_vis = if has_explicit_init_kf {
                init_kf.visible
            } else {
                init_kf
                    .visible
                    .or_else(|| prev_opt.as_ref().and_then(|p| p.visible))
            };
            let eff_bg = if has_explicit_init_kf {
                init_kf.background_color
            } else {
                init_kf
                    .background_color
                    .or_else(|| prev_opt.as_ref().and_then(|p| p.background_color))
            };

            let emit_matrix = match &prev_opt {
                Some(prev) if eff_matrix == prev.matrix => None,
                _ => Some(eff_matrix),
            };
            let emit_cx = match &prev_opt {
                Some(prev) if eff_cx == prev.color_transform => None,
                Some(_) => Some(eff_cx),
                None => (eff_cx != ColorTransform::IDENTITY || init_kf.color_transform.is_some())
                    .then_some(eff_cx),
            };
            let emit_ratio = match &prev_opt {
                Some(prev) if eff_ratio == prev.ratio => None,
                _ => eff_ratio,
            };
            let emit_filters = match &prev_opt {
                Some(prev) if eff_filters == prev.filters => None,
                _ => eff_filters.clone(),
            };
            let emit_blend = match &prev_opt {
                Some(prev) if eff_blend == prev.blend_mode => None,
                _ => eff_blend,
            };
            let emit_cache = match &prev_opt {
                Some(prev) if eff_cache == prev.cache_as_bitmap => None,
                _ => eff_cache,
            };
            let emit_vis = match &prev_opt {
                Some(prev) if eff_vis == prev.visible => None,
                _ => eff_vis,
            };
            let emit_bg = match &prev_opt {
                Some(prev) if eff_bg == prev.background_color => None,
                _ => eff_bg,
            };
            let emit_name = match &prev_opt {
                Some(prev) if tr.instance_name == prev.instance_name => None,
                _ => tr
                    .instance_name
                    .as_deref()
                    .map(|s| encode_tl_str(s, swf_version, codepage)),
            };
            let emit_clip_depth = if is_replace { None } else { tr.clip_depth };

            let needs_p3 = emit_filters.is_some()
                || emit_blend.is_some()
                || emit_cache.is_some()
                || emit_vis.is_some()
                || emit_bg.is_some()
                || tr.class_name.is_some()
                || tr.has_image;

            let char_opt = (!tr.character_id.is_stage()).then_some(tr.character_id);
            let place_tag = if needs_p3 {
                *needs_place3_version = true;
                TypedTag::PlaceObject3(PlaceObject3Tag {
                    is_move: is_replace,
                    depth: d,
                    has_image: tr.has_image,
                    has_class_name_flag: tr.class_name.is_some(),
                    reserved_flags2_hi: 0,
                    class_name: tr
                        .class_name
                        .as_deref()
                        .map(|s| encode_tl_str(s, swf_version, codepage)),
                    character_id: char_opt,
                    matrix: emit_matrix,
                    color_transform: emit_cx,
                    ratio: emit_ratio,
                    name: emit_name,
                    clip_depth: emit_clip_depth,
                    surface_filter_list: emit_filters
                        .as_ref()
                        .map(|fl| fl.iter().map(SwfFilter::from).collect()),
                    blend_mode: emit_blend.map(BlendMode::from),
                    bitmap_cache: emit_cache.map(u8::from),
                    visible: emit_vis.map(u8::from),
                    background_color: emit_bg,
                    clip_actions: tr.raw_clip_actions.clone(),
                })
            } else {
                TypedTag::PlaceObject2(PlaceObject2Tag {
                    is_move: is_replace,
                    depth: d,
                    character_id: char_opt,
                    matrix: emit_matrix,
                    color_transform: emit_cx,
                    ratio: emit_ratio,
                    name: emit_name,
                    clip_depth: emit_clip_depth,
                    clip_actions: tr.raw_clip_actions.clone(),
                })
            };
            out.push(alloc_slot(place_tag));

            depth_state.insert(
                d,
                LoweredDepthState {
                    track_id: tr.track_id,
                    end_frame: tr.end_frame,
                    instance_name: tr.instance_name.clone(),
                    clip_depth: tr.clip_depth,
                    has_clip_actions: tr.raw_clip_actions.is_some(),
                    matrix: eff_matrix,
                    color_transform: eff_cx,
                    ratio: eff_ratio,
                    filters: eff_filters,
                    blend_mode: eff_blend,
                    cache_as_bitmap: eff_cache,
                    visible: eff_vis,
                    background_color: eff_bg,
                },
            );
        }

        // 5. Emit minimal Move deltas for active continuing tracks that have a keyframe at `f`.
        if let Some(frame_moves) = moves_by_frame.get(&f) {
            for &(tr, kf) in frame_moves {
                let Some(st) = depth_state.get_mut(&tr.depth) else {
                    continue;
                };

                let d_matrix = kf.matrix.filter(|&m| m != st.matrix);
                let d_cx = kf.color_transform.filter(|&c| c != st.color_transform);
                let d_ratio = kf.ratio.filter(|&r| Some(r) != st.ratio);
                let d_filters = kf
                    .filters
                    .as_ref()
                    .filter(|fl| st.filters.as_ref() != Some(*fl))
                    .cloned();
                let d_blend = kf.blend_mode.filter(|&b| Some(b) != st.blend_mode);
                let d_cache = kf.cache_as_bitmap.filter(|&c| Some(c) != st.cache_as_bitmap);
                let d_vis = kf.visible.filter(|&v| Some(v) != st.visible);
                let d_bg = kf.background_color.filter(|&bg| Some(bg) != st.background_color);
                let d_name = kf
                    .name_override
                    .as_ref()
                    .filter(|n| st.instance_name.as_ref() != Some(*n))
                    .cloned();

                if d_matrix.is_none()
                    && d_cx.is_none()
                    && d_ratio.is_none()
                    && d_filters.is_none()
                    && d_blend.is_none()
                    && d_cache.is_none()
                    && d_vis.is_none()
                    && d_bg.is_none()
                    && d_name.is_none()
                {
                    continue;
                }

                if let Some(m) = d_matrix {
                    st.matrix = m;
                }
                if let Some(c) = d_cx {
                    st.color_transform = c;
                }
                if let Some(r) = d_ratio {
                    st.ratio = Some(r);
                }
                if let Some(ref fl) = d_filters {
                    st.filters = Some(fl.clone());
                }
                if let Some(b) = d_blend {
                    st.blend_mode = Some(b);
                }
                if let Some(cb) = d_cache {
                    st.cache_as_bitmap = Some(cb);
                }
                if let Some(v) = d_vis {
                    st.visible = Some(v);
                }
                if let Some(bg) = d_bg {
                    st.background_color = Some(bg);
                }
                if let Some(ref n) = d_name {
                    st.instance_name = Some(n.clone());
                }

                let needs_p3 = d_filters.is_some()
                    || d_blend.is_some()
                    || d_cache.is_some()
                    || d_vis.is_some()
                    || d_bg.is_some();

                let move_tag = if needs_p3 {
                    *needs_place3_version = true;
                    TypedTag::PlaceObject3(PlaceObject3Tag {
                        is_move: true,
                        depth: tr.depth,
                        has_image: false,
                        has_class_name_flag: false,
                        reserved_flags2_hi: 0,
                        class_name: None,
                        character_id: None,
                        matrix: d_matrix,
                        color_transform: d_cx,
                        ratio: d_ratio,
                        name: d_name
                            .as_deref()
                            .map(|s| encode_tl_str(s, swf_version, codepage)),
                        clip_depth: None,
                        surface_filter_list: d_filters
                            .as_ref()
                            .map(|fl| fl.iter().map(SwfFilter::from).collect()),
                        blend_mode: d_blend.map(BlendMode::from),
                        bitmap_cache: d_cache.map(u8::from),
                        visible: d_vis.map(u8::from),
                        background_color: d_bg,
                        clip_actions: None,
                    })
                } else {
                    TypedTag::PlaceObject2(PlaceObject2Tag {
                        is_move: true,
                        depth: tr.depth,
                        character_id: None,
                        matrix: d_matrix,
                        color_transform: d_cx,
                        ratio: d_ratio,
                        name: d_name
                            .as_deref()
                            .map(|s| encode_tl_str(s, swf_version, codepage)),
                        clip_depth: None,
                        clip_actions: None,
                    })
                };
                out.push(alloc_slot(move_tag));
            }
        }

        // 6. Emit preserved frame scripts / audio / cluster tags, then ShowFrame.
        out.extend(post_display_tags);
        out.push(alloc_slot(TypedTag::ShowFrame));
    }
}

// ============================================================================
// Cluster-Preserving Timeline Lowerer (for Tag-253 Cross-Tag Clusters Spanning
// Display or ShowFrame Markers)
// ============================================================================

#[derive(Clone)]
enum PreservedTimelineUnit {
    Single(TagSlot),
    Cluster {
        enter_frame: u16,
        exit_frame: u16,
        internal_show_frames: u16,
        slots: Vec<TagSlot>,
    },
}

impl PreservedTimelineUnit {
    fn defined_ids(&self) -> Vec<CharacterId> {
        match self {
            Self::Single(s) => s.defined_ids().into_iter().collect(),
            Self::Cluster { slots, .. } => {
                let mut ids = Vec::new();
                for s in slots {
                    for id in s.defined_ids() {
                        if !ids.contains(&id) {
                            ids.push(id);
                        }
                    }
                }
                ids
            }
        }
    }

    fn referenced_ids(&self) -> Vec<CharacterId> {
        match self {
            Self::Single(s) => s
                .referenced_ids()
                .into_iter()
                .chain(s.shape_bitmap_refs().iter().copied())
                .collect(),
            Self::Cluster { slots, .. } => {
                let mut refs = Vec::new();
                for s in slots {
                    for id in s
                        .referenced_ids()
                        .into_iter()
                        .chain(s.shape_bitmap_refs().iter().copied())
                    {
                        if !refs.contains(&id) {
                            refs.push(id);
                        }
                    }
                }
                refs
            }
        }
    }
}

#[derive(Clone)]
struct DesiredTrackLive<'a> {
    track: &'a TimelineTrack,
    next_kf_idx: usize,
    instance_name: Option<String>,
    matrix: Matrix2D,
    color_transform: ColorTransform,
    ratio: Option<u16>,
    filters: Option<Vec<FilterSpec>>,
    blend_mode: Option<BlendModeSpec>,
    cache_as_bitmap: Option<bool>,
    visible: Option<bool>,
    background_color: Option<Rgba>,
}

struct DesiredFrameTracker<'a> {
    cur_f: u16,
    starting_at: FxHashMap<u16, Vec<&'a TimelineTrack>>,
    ending_at: FxHashMap<u16, Vec<(u16, TrackId)>>,
    kf_depths_at: FxHashMap<u16, Vec<u16>>,
    active: BTreeMap<u16, DesiredTrackLive<'a>>,
}

impl<'a> DesiredFrameTracker<'a> {
    fn new(timeline: &'a TimelineModel) -> Self {
        let mut starting_at: FxHashMap<u16, Vec<&'a TimelineTrack>> = FxHashMap::default();
        let mut ending_at: FxHashMap<u16, Vec<(u16, TrackId)>> = FxHashMap::default();
        let mut kf_depths_at: FxHashMap<u16, Vec<u16>> = FxHashMap::default();
        for tr in &timeline.tracks {
            starting_at.entry(tr.start_frame).or_default().push(tr);
            ending_at
                .entry(tr.end_frame)
                .or_default()
                .push((tr.depth, tr.track_id));
            for kf in &tr.keyframes {
                if kf.frame > tr.start_frame && kf.frame <= tr.end_frame {
                    kf_depths_at.entry(kf.frame).or_default().push(tr.depth);
                }
            }
        }
        Self {
            cur_f: 0,
            starting_at,
            ending_at,
            kf_depths_at,
            active: BTreeMap::new(),
        }
    }

    fn advance_to(&mut self, target_f: u16) {
        if target_f <= self.cur_f {
            return;
        }
        for step_f in (self.cur_f + 1)..=target_f {
            if step_f > 1 {
                if let Some(ended) = self.ending_at.get(&(step_f - 1)) {
                    for &(d, tid) in ended {
                        if self.active.get(&d).is_some_and(|l| l.track.track_id == tid) {
                            self.active.remove(&d);
                        }
                    }
                }
            }
            if let Some(starts) = self.starting_at.get(&step_f) {
                for &tr in starts {
                    let mut live = DesiredTrackLive {
                        track: tr,
                        next_kf_idx: 0,
                        instance_name: tr.instance_name.clone(),
                        matrix: Matrix2D::IDENTITY,
                        color_transform: ColorTransform::IDENTITY,
                        ratio: None,
                        filters: None,
                        blend_mode: None,
                        cache_as_bitmap: None,
                        visible: None,
                        background_color: None,
                    };
                    Self::apply_keyframes_up_to(&mut live, step_f);
                    self.active.insert(tr.depth, live);
                }
            }
            if let Some(depths) = self.kf_depths_at.get(&step_f) {
                for &d in depths {
                    if let Some(live) = self.active.get_mut(&d) {
                        Self::apply_keyframes_up_to(live, step_f);
                    }
                }
            }
        }
        self.cur_f = target_f;
    }

    fn apply_keyframes_up_to(live: &mut DesiredTrackLive<'a>, f: u16) {
        while let Some(kf) = live.track.keyframes.get(live.next_kf_idx) {
            if kf.frame > f {
                break;
            }
            if let Some(m) = kf.matrix {
                live.matrix = m;
            }
            if let Some(c) = kf.color_transform {
                live.color_transform = c;
            }
            if let Some(r) = kf.ratio {
                live.ratio = Some(r);
            }
            if let Some(ref fl) = kf.filters {
                live.filters = Some(fl.clone());
            }
            if let Some(b) = kf.blend_mode {
                live.blend_mode = Some(b);
            }
            if let Some(cb) = kf.cache_as_bitmap {
                live.cache_as_bitmap = Some(cb);
            }
            if let Some(v) = kf.visible {
                live.visible = Some(v);
            }
            if let Some(bg) = kf.background_color {
                live.background_color = Some(bg);
            }
            if let Some(ref n) = kf.name_override {
                live.instance_name = Some(n.clone());
            }
            live.next_kf_idx += 1;
        }
    }
}

fn extract_normalized_place_from_typed(
    typed: &TypedTag,
    swf_version: u8,
    codepage: SwfCodepage,
) -> Option<NormalizedPlace> {
    match typed {
        TypedTag::PlaceObject(p) => Some(NormalizedPlace {
            is_move: false,
            depth: p.depth,
            character_id: Some(p.character_id),
            class_name: None,
            has_image: false,
            matrix: Some(p.matrix),
            color_transform: p.color_transform,
            ratio: None,
            name: None,
            clip_depth: None,
            filters: None,
            blend_mode: None,
            cache_as_bitmap: None,
            visible: None,
            background_color: None,
            clip_actions: None,
        }),
        TypedTag::PlaceObject2(p) => Some(NormalizedPlace {
            is_move: p.is_move,
            depth: p.depth,
            character_id: p.character_id,
            class_name: None,
            has_image: false,
            matrix: p.matrix,
            color_transform: p.color_transform,
            ratio: p.ratio,
            name: p
                .name
                .as_ref()
                .map(|s| decode_tl_str(s, swf_version, codepage)),
            clip_depth: p.clip_depth,
            filters: None,
            blend_mode: None,
            cache_as_bitmap: None,
            visible: None,
            background_color: None,
            clip_actions: p.clip_actions.clone(),
        }),
        TypedTag::PlaceObject3(p)
        | TypedTag::PlaceObject4(afdec_swf::tag::PlaceObject4Tag { base: p, .. }) => {
            Some(NormalizedPlace {
                is_move: p.is_move,
                depth: p.depth,
                character_id: p.character_id,
                class_name: p
                    .class_name
                    .as_ref()
                    .map(|s| decode_tl_str(s, swf_version, codepage)),
                has_image: p.has_image,
                matrix: p.matrix,
                color_transform: p.color_transform,
                ratio: p.ratio,
                name: p
                    .name
                    .as_ref()
                    .map(|s| decode_tl_str(s, swf_version, codepage)),
                clip_depth: p.clip_depth,
                filters: p
                    .surface_filter_list
                    .as_ref()
                    .map(|fl| fl.iter().map(FilterSpec::from).collect()),
                blend_mode: p.blend_mode.map(BlendModeSpec::from),
                cache_as_bitmap: p.bitmap_cache.map(|v| v != 0),
                visible: p.visible.map(|v| v != 0),
                background_color: p.background_color,
                clip_actions: p.clip_actions.clone(),
            })
        }
        _ => None,
    }
}

fn clamp_out_of_locked_cluster_interiors(
    f: u16,
    locked_spans: &[(u16, u16)],
) -> u16 {
    let mut out = f;
    for &(enter_f, exit_f) in locked_spans {
        if out > enter_f && out < exit_f {
            out = enter_f;
        }
    }
    out
}

fn build_cluster_preserving_tags(
    original_tags: &[TagSlot],
    is_root: bool,
    timeline: &TimelineModel,
    swf_version: u8,
    codepage: SwfCodepage,
    needs_place3_version: &mut bool,
) -> Result<Vec<TagSlot>, GraphError> {
    let mut next_sid = original_tags
        .iter()
        .map(|t| t.slot_id.0)
        .max()
        .unwrap_or(0)
        .saturating_add(1);

    let mut earliest_needed: FxHashMap<CharacterId, u16> = FxHashMap::default();
    for tr in &timeline.tracks {
        if !tr.character_id.is_stage() {
            earliest_needed
                .entry(tr.character_id)
                .and_modify(|f| *f = (*f).min(tr.start_frame))
                .or_insert(tr.start_frame);
        }
    }

    let clamped_frames = timeline.frame_count.max(1);
    let mut pre_frame_global: Vec<TagSlot> = Vec::new();
    let mut raw_units: Vec<(usize, u16, PreservedTimelineUnit)> = Vec::new();
    let mut locked_spans: Vec<(u16, u16)> = Vec::new();
    let mut min_required_frames: u16 = 1;

    let mut cur_frame = 1u16;
    let mut idx = 0usize;
    while idx < original_tags.len() {
        let slot = &original_tags[idx];
        if slot.code == tag_code::END {
            break;
        }
        if let Some(cid) = slot.cluster_id {
            let first_idx = idx;
            let enter_frame = cur_frame;
            let mut internal_show_frames = 0u16;
            let mut c_slots = Vec::new();
            while idx < original_tags.len() && original_tags[idx].cluster_id == Some(cid) {
                let cs = &original_tags[idx];
                if cs.code == tag_code::END {
                    break;
                }
                if cs.code == tag_code::SHOW_FRAME {
                    internal_show_frames = internal_show_frames.saturating_add(1);
                    cur_frame = cur_frame.saturating_add(1);
                }
                c_slots.push(cs.clone());
                idx += 1;
            }
            let exit_frame = cur_frame;
            let req_f = if internal_show_frames > 0 {
                locked_spans.push((enter_frame, exit_frame));
                enter_frame.saturating_add(internal_show_frames - 1)
            } else {
                enter_frame
            };
            min_required_frames = min_required_frames.max(req_f);
            raw_units.push((
                first_idx,
                enter_frame,
                PreservedTimelineUnit::Cluster {
                    enter_frame,
                    exit_frame,
                    internal_show_frames,
                    slots: c_slots,
                },
            ));
            continue;
        }

        idx += 1;
        if slot.code == tag_code::SHOW_FRAME {
            cur_frame = cur_frame.saturating_add(1);
            continue;
        }
        if is_display_or_frame_marker(slot.code) {
            continue;
        }
        if is_root
            && (slot.code == tag_code::FILE_ATTRIBUTES
                || (cur_frame == 1
                    && matches!(
                        slot.code,
                        tag_code::SET_BACKGROUND_COLOR
                            | tag_code::METADATA
                            | tag_code::SCRIPT_LIMITS
                            | tag_code::ENABLE_DEBUGGER
                            | tag_code::ENABLE_DEBUGGER2
                            | tag_code::PRODUCT_INFO
                            | tag_code::PROTECT
                            | tag_code::JPEG_TABLES
                            | tag_code::DEFINE_SCENE_AND_FRAME_LABEL_DATA
                    )))
        {
            pre_frame_global.push(slot.clone());
            continue;
        }
        if cur_frame > clamped_frames && is_frame_trigger_tag_on_truncated_frame(slot) {
            continue;
        }
        raw_units.push((
            idx - 1,
            cur_frame,
            PreservedTimelineUnit::Single(slot.clone()),
        ));
    }

    if timeline.frame_count < min_required_frames {
        return Err(GraphError::TopologyViolation(format!(
            "cannot shrink timeline frame_count to {} below protected multi-frame AVM1 Tag-253 cluster span (requires >= {min_required_frames} frames)",
            timeline.frame_count
        )));
    }

    if is_root {
        if let Some(fa_pos) = pre_frame_global
            .iter()
            .position(|t| t.code == tag_code::FILE_ATTRIBUTES)
        {
            if fa_pos != 0 {
                let fa = pre_frame_global.remove(fa_pos);
                pre_frame_global.insert(0, fa);
            }
        }
        for slot in &mut pre_frame_global {
            sync_scene_and_frame_label_tag(slot, timeline, swf_version, codepage);
        }
    }

    let mut units_by_frame: BTreeMap<u16, Vec<(usize, PreservedTimelineUnit)>> = BTreeMap::new();
    for (orig_idx, orig_f, mut unit) in raw_units {
        if is_root {
            if let PreservedTimelineUnit::Single(ref mut slot) = unit {
                sync_scene_and_frame_label_tag(slot, timeline, swf_version, codepage);
            }
        }
        let target_frame = match &unit {
            PreservedTimelineUnit::Cluster { enter_frame, .. } => *enter_frame,
            PreservedTimelineUnit::Single(slot) => {
                let mut tf = orig_f.min(clamped_frames);
                for def_id in slot.defined_ids() {
                    if let Some(&need_f) = earliest_needed.get(&def_id) {
                        if need_f < tf {
                            tf = need_f;
                        }
                    }
                }
                clamp_out_of_locked_cluster_interiors(tf, &locked_spans)
            }
        };
        units_by_frame
            .entry(target_frame)
            .or_default()
            .push((orig_idx, unit));
    }

    // Fixed-point dependency hoisting across frames for non-cluster Single definitions.
    for _pass in 0..16 {
        let mut def_frame: FxHashMap<CharacterId, u16> = FxHashMap::default();
        for (&f, list) in &units_by_frame {
            for (_, u) in list {
                for id in u.defined_ids() {
                    def_frame.insert(id, f);
                }
            }
        }
        let mut must_move: FxHashMap<CharacterId, u16> = FxHashMap::default();
        for (&f, list) in &units_by_frame {
            for (_, u) in list {
                for r in u.referenced_ids() {
                    if let Some(&df) = def_frame.get(&r) {
                        if df > f {
                            let clamped_tf =
                                clamp_out_of_locked_cluster_interiors(f, &locked_spans);
                            must_move
                                .entry(r)
                                .and_modify(|e| *e = (*e).min(clamped_tf))
                                .or_insert(clamped_tf);
                        }
                    }
                }
            }
        }
        if must_move.is_empty() {
            break;
        }
        let mut moved_by_frame: BTreeMap<u16, Vec<(usize, PreservedTimelineUnit)>> =
            BTreeMap::new();
        for (&cur_f, list) in units_by_frame.iter_mut() {
            let mut keep = Vec::with_capacity(list.len());
            for (orig_idx, u) in list.drain(..) {
                if let PreservedTimelineUnit::Single(ref s) = u {
                    let def_tf = s
                        .defined_ids()
                        .iter()
                        .filter_map(|id| must_move.get(id).copied())
                        .min();
                    let comp_tf =
                        slot_companion_owner(s).and_then(|owner| must_move.get(&owner).copied());
                    if let Some(tf) = [def_tf, comp_tf]
                        .into_iter()
                        .flatten()
                        .min()
                        .map(|t| clamp_out_of_locked_cluster_interiors(t, &locked_spans))
                        .filter(|&t| t < cur_f)
                    {
                        moved_by_frame.entry(tf).or_default().push((orig_idx, u));
                        continue;
                    }
                }
                keep.push((orig_idx, u));
            }
            *list = keep;
        }
        if moved_by_frame.is_empty() {
            break;
        }
        for (tf, mut moved) in moved_by_frame {
            let entry = units_by_frame.entry(tf).or_default();
            entry.append(&mut moved);
            entry.sort_by_key(|(orig_idx, _)| *orig_idx);
        }
    }

    let mut labels_by_frame: FxHashMap<u16, Vec<&FrameLabelEntry>> = FxHashMap::default();
    for lbl in &timeline.labels {
        labels_by_frame.entry(lbl.frame).or_default().push(lbl);
    }

    let mut out = pre_frame_global;
    let mut defined_so_far: FxHashSet<CharacterId> = FxHashSet::default();
    for s in &out {
        for id in s.defined_ids() {
            defined_so_far.insert(id);
        }
    }
    let mut emitted_labels: FxHashSet<(u16, String, bool)> = FxHashSet::default();
    let mut depth_state: BTreeMap<u16, LoweredDepthState> = BTreeMap::new();
    let mut desired = DesiredFrameTracker::new(timeline);

    let mut f = 1u16;
    while f <= timeline.frame_count {
        let mut post_display_tags: Vec<TagSlot> = Vec::new();
        loop {
            let Some(mut unit_list) = units_by_frame.remove(&f) else {
                break;
            };
            let mut jumped_to_new_frame = false;
            let mut idx_u = 0usize;
            while idx_u < unit_list.len() {
                // Take ownership while leaving later elements inspectable if a multi-frame
                // cluster needs pre-cluster independent definitions pulled ahead.
                let is_multiframe_cluster = matches!(
                    unit_list[idx_u].1,
                    PreservedTimelineUnit::Cluster {
                        internal_show_frames,
                        ..
                    } if internal_show_frames > 0
                );
                if is_multiframe_cluster {
                    let exit_f = match unit_list[idx_u].1 {
                        PreservedTimelineUnit::Cluster { exit_frame, .. } => exit_frame,
                        _ => f,
                    };
                    // Pull ahead any later non-cluster definition (and its transitive non-cluster
                    // dependencies) on frame `f` needed before `exit_f` whose own references are
                    // independent of the cluster.
                    let mut needed_before_exit: FxHashSet<CharacterId> = earliest_needed
                        .iter()
                        .filter_map(|(&id, &nf)| (nf < exit_f).then_some(id))
                        .collect();
                    for j in ((idx_u + 1)..unit_list.len()).rev() {
                        if let PreservedTimelineUnit::Single(ref s) = unit_list[j].1 {
                            if s.defined_ids()
                                .iter()
                                .any(|id| needed_before_exit.contains(id))
                            {
                                for r in s
                                    .referenced_ids()
                                    .into_iter()
                                    .chain(s.shape_bitmap_refs().iter().copied())
                                {
                                    needed_before_exit.insert(r);
                                }
                            }
                        }
                    }
                    for j in (idx_u + 1)..unit_list.len() {
                        let pull = match &unit_list[j].1 {
                            PreservedTimelineUnit::Single(s) => {
                                !is_standalone_post_display_tag(s)
                                    && (s
                                        .defined_ids()
                                        .iter()
                                        .any(|id| needed_before_exit.contains(id))
                                        || slot_companion_owner(s)
                                            .is_some_and(|ow| needed_before_exit.contains(&ow)))
                                    && s.referenced_ids()
                                        .into_iter()
                                        .chain(s.shape_bitmap_refs().iter().copied())
                                        .all(|r| defined_so_far.contains(&r))
                            }
                            PreservedTimelineUnit::Cluster { .. } => false,
                        };
                        if pull {
                            let PreservedTimelineUnit::Single(pulled) =
                                std::mem::replace(
                                    &mut unit_list[j].1,
                                    PreservedTimelineUnit::Single(TagSlot::new_parsed(
                                        TagSlotId(0),
                                        TypedTag::End,
                                    )),
                                )
                            else {
                                unreachable!()
                            };
                            for id in pulled.defined_ids() {
                                defined_so_far.insert(id);
                            }
                            out.push(pulled);
                        }
                    }
                }

                let (_, unit) = &unit_list[idx_u];
                match unit {
                    PreservedTimelineUnit::Single(s) => {
                        // Skip placeholder slots consumed by pre-cluster pull-ahead.
                        if s.slot_id == TagSlotId(0) && s.code == tag_code::END {
                            idx_u += 1;
                            continue;
                        }
                        if is_standalone_post_display_tag(s) {
                            post_display_tags.push(s.clone());
                        } else {
                            for id in s.defined_ids() {
                                defined_so_far.insert(id);
                            }
                            out.push(s.clone());
                        }
                    }
                    PreservedTimelineUnit::Cluster {
                        enter_frame,
                        exit_frame,
                        internal_show_frames,
                        slots,
                    } => {
                        if *internal_show_frames > 0 {
                            // Collect depths & labels already handled on `enter_frame` inside
                            // this multi-frame cluster before its first internal ShowFrame.
                            let mut cluster_entry_depths = FxHashSet::default();
                            let mut cluster_entry_labels = FxHashSet::default();
                            for cs in slots {
                                if cs.code == tag_code::SHOW_FRAME {
                                    break;
                                }
                                if let TagPayload::Parsed(ref typed) = cs.payload {
                                    if let Some(np) = extract_normalized_place_from_typed(
                                        typed,
                                        swf_version,
                                        codepage,
                                    ) {
                                        cluster_entry_depths.insert(np.depth);
                                    } else if let TypedTag::RemoveObject(r) = &**typed {
                                        cluster_entry_depths.insert(r.depth);
                                    } else if let TypedTag::RemoveObject2(r) = &**typed {
                                        cluster_entry_depths.insert(r.depth);
                                    } else if let TypedTag::FrameLabel(fl) = &**typed {
                                        cluster_entry_labels.insert((
                                            *enter_frame,
                                            decode_tl_str(&fl.name, swf_version, codepage),
                                            fl.is_anchor,
                                        ));
                                    }
                                }
                            }
                            desired.advance_to(*enter_frame);
                            reconcile_frame_display_state(
                                *enter_frame,
                                &labels_by_frame,
                                &desired,
                                Some(&cluster_entry_depths),
                                Some(&cluster_entry_labels),
                                Some(&defined_so_far),
                                swf_version,
                                codepage,
                                &mut next_sid,
                                needs_place3_version,
                                &mut emitted_labels,
                                &mut depth_state,
                                &mut out,
                            );
                        }

                        // Emit the entire multi-slot cluster 100% verbatim and contiguously,
                        // advancing `depth_state`, `defined_so_far`, and `emitted_labels`.
                        let mut cf = *enter_frame;
                        for cs in slots {
                            desired.advance_to(cf);
                            for id in cs.defined_ids() {
                                defined_so_far.insert(id);
                            }
                            if let TagPayload::Parsed(ref typed) = cs.payload {
                                match &**typed {
                                    TypedTag::ShowFrame => {
                                        cf = cf.saturating_add(1);
                                    }
                                    TypedTag::FrameLabel(fl) => {
                                        emitted_labels.insert((
                                            cf,
                                            decode_tl_str(&fl.name, swf_version, codepage),
                                            fl.is_anchor,
                                        ));
                                    }
                                    TypedTag::RemoveObject(r) => {
                                        depth_state.remove(&r.depth);
                                    }
                                    TypedTag::RemoveObject2(r) => {
                                        depth_state.remove(&r.depth);
                                    }
                                    other => {
                                        if let Some(np) = extract_normalized_place_from_typed(
                                            other,
                                            swf_version,
                                            codepage,
                                        ) {
                                            apply_cluster_place_to_depth_state(
                                                np,
                                                &desired,
                                                &mut depth_state,
                                            );
                                        }
                                    }
                                }
                            }
                            out.push(cs.clone());
                        }
                        if *exit_frame > f {
                            f = *exit_frame;
                            jumped_to_new_frame = true;
                        }
                    }
                }
                idx_u += 1;
            }
            if !jumped_to_new_frame || f > timeline.frame_count {
                break;
            }
        }

        if f > timeline.frame_count {
            out.extend(post_display_tags);
            break;
        }

        desired.advance_to(f);
        reconcile_frame_display_state(
            f,
            &labels_by_frame,
            &desired,
            None,
            None,
            None,
            swf_version,
            codepage,
            &mut next_sid,
            needs_place3_version,
            &mut emitted_labels,
            &mut depth_state,
            &mut out,
        );
        out.extend(post_display_tags);
        let sid = TagSlotId(next_sid);
        next_sid = next_sid.saturating_add(1);
        out.push(TagSlot::new_parsed(sid, TypedTag::ShowFrame));
        f = f.saturating_add(1);
    }

    out.push(TagSlot::new_parsed(TagSlotId(next_sid), TypedTag::End));
    Ok(out)
}

fn apply_cluster_place_to_depth_state(
    p: NormalizedPlace,
    desired: &DesiredFrameTracker<'_>,
    depth_state: &mut BTreeMap<u16, LoweredDepthState>,
) {
    match (p.character_id, p.is_move) {
        (Some(char_id), false) => {
            let eff_matrix = p.matrix.unwrap_or(Matrix2D::IDENTITY);
            let eff_cx = p.color_transform.unwrap_or(ColorTransform::IDENTITY);
            let matched = desired.active.get(&p.depth).filter(|l| {
                l.track.character_id == char_id && l.track.class_name == p.class_name
            });
            let (tid, end_f) = matched.map_or((TrackId(u32::MAX), 0), |l| {
                (l.track.track_id, l.track.end_frame)
            });
            depth_state.insert(
                p.depth,
                LoweredDepthState {
                    track_id: tid,
                    end_frame: end_f,
                    instance_name: p.name,
                    clip_depth: p.clip_depth,
                    has_clip_actions: p.clip_actions.is_some(),
                    matrix: eff_matrix,
                    color_transform: eff_cx,
                    ratio: p.ratio,
                    filters: p.filters,
                    blend_mode: p.blend_mode,
                    cache_as_bitmap: p.cache_as_bitmap,
                    visible: p.visible,
                    background_color: p.background_color,
                },
            );
        }
        (Some(char_id), true) => {
            let prev = depth_state.remove(&p.depth);
            let eff_matrix = p
                .matrix
                .unwrap_or_else(|| prev.as_ref().map_or(Matrix2D::IDENTITY, |pr| pr.matrix));
            let eff_cx = p.color_transform.unwrap_or_else(|| {
                prev.as_ref()
                    .map_or(ColorTransform::IDENTITY, |pr| pr.color_transform)
            });
            let eff_name = p
                .name
                .or_else(|| prev.as_ref().and_then(|pr| pr.instance_name.clone()));
            let eff_clip = p
                .clip_depth
                .or_else(|| prev.as_ref().and_then(|pr| pr.clip_depth));
            let eff_ratio = p.ratio.or_else(|| prev.as_ref().and_then(|pr| pr.ratio));
            let eff_filters = p
                .filters
                .or_else(|| prev.as_ref().and_then(|pr| pr.filters.clone()));
            let eff_blend = p
                .blend_mode
                .or_else(|| prev.as_ref().and_then(|pr| pr.blend_mode));
            let eff_cache = p
                .cache_as_bitmap
                .or_else(|| prev.as_ref().and_then(|pr| pr.cache_as_bitmap));
            let eff_vis = p
                .visible
                .or_else(|| prev.as_ref().and_then(|pr| pr.visible));
            let eff_bg = p
                .background_color
                .or_else(|| prev.as_ref().and_then(|pr| pr.background_color));
            let matched = desired
                .active
                .get(&p.depth)
                .filter(|l| l.track.character_id == char_id);
            let (tid, end_f) = matched.map_or((TrackId(u32::MAX), 0), |l| {
                (l.track.track_id, l.track.end_frame)
            });
            depth_state.insert(
                p.depth,
                LoweredDepthState {
                    track_id: tid,
                    end_frame: end_f,
                    instance_name: eff_name,
                    clip_depth: eff_clip,
                    has_clip_actions: p.clip_actions.is_some(),
                    matrix: eff_matrix,
                    color_transform: eff_cx,
                    ratio: eff_ratio,
                    filters: eff_filters,
                    blend_mode: eff_blend,
                    cache_as_bitmap: eff_cache,
                    visible: eff_vis,
                    background_color: eff_bg,
                },
            );
        }
        (None, true) => {
            if let Some(st) = depth_state.get_mut(&p.depth) {
                if let Some(m) = p.matrix {
                    st.matrix = m;
                }
                if let Some(c) = p.color_transform {
                    st.color_transform = c;
                }
                if let Some(r) = p.ratio {
                    st.ratio = Some(r);
                }
                if let Some(fl) = p.filters {
                    st.filters = Some(fl);
                }
                if let Some(b) = p.blend_mode {
                    st.blend_mode = Some(b);
                }
                if let Some(cb) = p.cache_as_bitmap {
                    st.cache_as_bitmap = Some(cb);
                }
                if let Some(v) = p.visible {
                    st.visible = Some(v);
                }
                if let Some(bg) = p.background_color {
                    st.background_color = Some(bg);
                }
                if let Some(n) = p.name {
                    st.instance_name = Some(n);
                }
            }
        }
        (None, false) => {
            if p.class_name.is_some() {
                let eff_matrix = p.matrix.unwrap_or(Matrix2D::IDENTITY);
                let eff_cx = p.color_transform.unwrap_or(ColorTransform::IDENTITY);
                let matched = desired.active.get(&p.depth).filter(|l| {
                    l.track.character_id.is_stage() && l.track.class_name == p.class_name
                });
                let (tid, end_f) = matched.map_or((TrackId(u32::MAX), 0), |l| {
                    (l.track.track_id, l.track.end_frame)
                });
                depth_state.insert(
                    p.depth,
                    LoweredDepthState {
                        track_id: tid,
                        end_frame: end_f,
                        instance_name: p.name,
                        clip_depth: p.clip_depth,
                        has_clip_actions: p.clip_actions.is_some(),
                        matrix: eff_matrix,
                        color_transform: eff_cx,
                        ratio: p.ratio,
                        filters: p.filters,
                        blend_mode: p.blend_mode,
                        cache_as_bitmap: p.cache_as_bitmap,
                        visible: p.visible,
                        background_color: p.background_color,
                    },
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn reconcile_frame_display_state(
    f: u16,
    labels_by_frame: &FxHashMap<u16, Vec<&FrameLabelEntry>>,
    desired: &DesiredFrameTracker<'_>,
    skip_depths: Option<&FxHashSet<u16>>,
    skip_labels: Option<&FxHashSet<(u16, String, bool)>>,
    require_defined: Option<&FxHashSet<CharacterId>>,
    swf_version: u8,
    codepage: SwfCodepage,
    next_sid: &mut u32,
    needs_place3_version: &mut bool,
    emitted_labels: &mut FxHashSet<(u16, String, bool)>,
    depth_state: &mut BTreeMap<u16, LoweredDepthState>,
    out: &mut Vec<TagSlot>,
) {
    let mut alloc = |tag: TypedTag| -> TagSlot {
        let sid = TagSlotId(*next_sid);
        *next_sid = next_sid.saturating_add(1);
        TagSlot::new_parsed(sid, tag)
    };

    if let Some(lbls) = labels_by_frame.get(&f) {
        for lbl in lbls {
            let key = (f, lbl.name.clone(), lbl.is_anchor);
            if emitted_labels.contains(&key)
                || skip_labels.is_some_and(|sk| sk.contains(&key))
            {
                continue;
            }
            emitted_labels.insert(key);
            out.push(alloc(TypedTag::FrameLabel(FrameLabelTag {
                name: encode_tl_str(&lbl.name, swf_version, codepage),
                is_anchor: lbl.is_anchor,
            })));
        }
    }

    let current_depths: Vec<u16> = depth_state.keys().copied().collect();
    let mut replaced_depths: FxHashSet<u16> = FxHashSet::default();
    for d in current_depths {
        if skip_depths.is_some_and(|sk| sk.contains(&d)) {
            continue;
        }
        match desired.active.get(&d) {
            None => {
                depth_state.remove(&d);
                out.push(alloc(TypedTag::RemoveObject2(RemoveObject2Tag { depth: d })));
            }
            Some(live) if depth_state[&d].track_id != live.track.track_id => {
                let new_tr = live.track;
                if require_defined.is_some_and(|defs| {
                    !new_tr.character_id.is_stage() && !defs.contains(&new_tr.character_id)
                }) {
                    continue;
                }
                let prev = &depth_state[&d];
                let sticky_cleared = (prev.filters.is_some() && live.filters.is_none())
                    || (prev.blend_mode.is_some() && live.blend_mode.is_none())
                    || (prev.cache_as_bitmap.is_some() && live.cache_as_bitmap.is_none())
                    || (prev.visible.is_some() && live.visible.is_none())
                    || (prev.background_color.is_some() && live.background_color.is_none())
                    || (prev.ratio.is_some() && live.ratio.is_none());
                let can_rep = new_tr.replaced_from_track_id == Some(prev.track_id)
                    && new_tr.clip_depth == prev.clip_depth
                    && live.instance_name == prev.instance_name
                    && new_tr.raw_clip_actions.is_none()
                    && !prev.has_clip_actions
                    && !sticky_cleared;
                if can_rep {
                    replaced_depths.insert(d);
                } else {
                    depth_state.remove(&d);
                    out.push(alloc(TypedTag::RemoveObject2(RemoveObject2Tag { depth: d })));
                }
            }
            Some(_) => {}
        }
    }

    for (&d, live) in &desired.active {
        if skip_depths.is_some_and(|sk| sk.contains(&d)) {
            continue;
        }
        let tr = live.track;
        if !depth_state.contains_key(&d) || replaced_depths.contains(&d) {
            if require_defined.is_some_and(|defs| {
                !tr.character_id.is_stage() && !defs.contains(&tr.character_id)
            }) {
                continue;
            }
            let prev_opt = replaced_depths
                .contains(&d)
                .then(|| depth_state.remove(&d))
                .flatten();
            let is_replace = prev_opt.is_some();
            let has_init_cx_kf = tr
                .keyframes
                .first()
                .is_some_and(|k| k.frame <= f && k.color_transform.is_some());

            let emit_matrix = match &prev_opt {
                Some(prev) if live.matrix == prev.matrix => None,
                _ => Some(live.matrix),
            };
            let emit_cx = match &prev_opt {
                Some(prev) if live.color_transform == prev.color_transform => None,
                Some(_) => Some(live.color_transform),
                None => (live.color_transform != ColorTransform::IDENTITY || has_init_cx_kf)
                    .then_some(live.color_transform),
            };
            let emit_ratio = match &prev_opt {
                Some(prev) if live.ratio == prev.ratio => None,
                _ => live.ratio,
            };
            let emit_filters = match &prev_opt {
                Some(prev) if live.filters == prev.filters => None,
                _ => live.filters.clone(),
            };
            let emit_blend = match &prev_opt {
                Some(prev) if live.blend_mode == prev.blend_mode => None,
                _ => live.blend_mode,
            };
            let emit_cache = match &prev_opt {
                Some(prev) if live.cache_as_bitmap == prev.cache_as_bitmap => None,
                _ => live.cache_as_bitmap,
            };
            let emit_vis = match &prev_opt {
                Some(prev) if live.visible == prev.visible => None,
                _ => live.visible,
            };
            let emit_bg = match &prev_opt {
                Some(prev) if live.background_color == prev.background_color => None,
                _ => live.background_color,
            };
            let emit_name = match &prev_opt {
                Some(prev) if live.instance_name == prev.instance_name => None,
                _ => live
                    .instance_name
                    .as_deref()
                    .map(|s| encode_tl_str(s, swf_version, codepage)),
            };
            let emit_clip_depth = if is_replace { None } else { tr.clip_depth };

            let needs_p3 = emit_filters.is_some()
                || emit_blend.is_some()
                || emit_cache.is_some()
                || emit_vis.is_some()
                || emit_bg.is_some()
                || tr.class_name.is_some()
                || tr.has_image;

            let char_opt = (!tr.character_id.is_stage()).then_some(tr.character_id);
            let place_tag = if needs_p3 {
                *needs_place3_version = true;
                TypedTag::PlaceObject3(PlaceObject3Tag {
                    is_move: is_replace,
                    depth: d,
                    has_image: tr.has_image,
                    has_class_name_flag: tr.class_name.is_some(),
                    reserved_flags2_hi: 0,
                    class_name: tr
                        .class_name
                        .as_deref()
                        .map(|s| encode_tl_str(s, swf_version, codepage)),
                    character_id: char_opt,
                    matrix: emit_matrix,
                    color_transform: emit_cx,
                    ratio: emit_ratio,
                    name: emit_name,
                    clip_depth: emit_clip_depth,
                    surface_filter_list: emit_filters
                        .as_ref()
                        .map(|fl| fl.iter().map(SwfFilter::from).collect()),
                    blend_mode: emit_blend.map(BlendMode::from),
                    bitmap_cache: emit_cache.map(u8::from),
                    visible: emit_vis.map(u8::from),
                    background_color: emit_bg,
                    clip_actions: tr.raw_clip_actions.clone(),
                })
            } else {
                TypedTag::PlaceObject2(PlaceObject2Tag {
                    is_move: is_replace,
                    depth: d,
                    character_id: char_opt,
                    matrix: emit_matrix,
                    color_transform: emit_cx,
                    ratio: emit_ratio,
                    name: emit_name,
                    clip_depth: emit_clip_depth,
                    clip_actions: tr.raw_clip_actions.clone(),
                })
            };
            out.push(alloc(place_tag));
            depth_state.insert(
                d,
                LoweredDepthState {
                    track_id: tr.track_id,
                    end_frame: tr.end_frame,
                    instance_name: live.instance_name.clone(),
                    clip_depth: tr.clip_depth,
                    has_clip_actions: tr.raw_clip_actions.is_some(),
                    matrix: live.matrix,
                    color_transform: live.color_transform,
                    ratio: live.ratio,
                    filters: live.filters.clone(),
                    blend_mode: live.blend_mode,
                    cache_as_bitmap: live.cache_as_bitmap,
                    visible: live.visible,
                    background_color: live.background_color,
                },
            );
        } else if let Some(st) = depth_state.get_mut(&d) {
            let d_matrix = (live.matrix != st.matrix).then_some(live.matrix);
            let d_cx =
                (live.color_transform != st.color_transform).then_some(live.color_transform);
            let d_ratio = live.ratio.filter(|&r| Some(r) != st.ratio);
            let d_filters = live
                .filters
                .as_ref()
                .filter(|fl| st.filters.as_ref() != Some(*fl))
                .cloned();
            let d_blend = live.blend_mode.filter(|&b| Some(b) != st.blend_mode);
            let d_cache = live
                .cache_as_bitmap
                .filter(|&c| Some(c) != st.cache_as_bitmap);
            let d_vis = live.visible.filter(|&v| Some(v) != st.visible);
            let d_bg = live
                .background_color
                .filter(|&bg| Some(bg) != st.background_color);
            let d_name = live
                .instance_name
                .as_ref()
                .filter(|n| st.instance_name.as_ref() != Some(*n))
                .cloned();

            if d_matrix.is_none()
                && d_cx.is_none()
                && d_ratio.is_none()
                && d_filters.is_none()
                && d_blend.is_none()
                && d_cache.is_none()
                && d_vis.is_none()
                && d_bg.is_none()
                && d_name.is_none()
            {
                continue;
            }
            if let Some(m) = d_matrix {
                st.matrix = m;
            }
            if let Some(c) = d_cx {
                st.color_transform = c;
            }
            if let Some(r) = d_ratio {
                st.ratio = Some(r);
            }
            if let Some(ref fl) = d_filters {
                st.filters = Some(fl.clone());
            }
            if let Some(b) = d_blend {
                st.blend_mode = Some(b);
            }
            if let Some(cb) = d_cache {
                st.cache_as_bitmap = Some(cb);
            }
            if let Some(v) = d_vis {
                st.visible = Some(v);
            }
            if let Some(bg) = d_bg {
                st.background_color = Some(bg);
            }
            if let Some(ref n) = d_name {
                st.instance_name = Some(n.clone());
            }
            let needs_p3 = d_filters.is_some()
                || d_blend.is_some()
                || d_cache.is_some()
                || d_vis.is_some()
                || d_bg.is_some();
            let move_tag = if needs_p3 {
                *needs_place3_version = true;
                TypedTag::PlaceObject3(PlaceObject3Tag {
                    is_move: true,
                    depth: d,
                    has_image: false,
                    has_class_name_flag: false,
                    reserved_flags2_hi: 0,
                    class_name: None,
                    character_id: None,
                    matrix: d_matrix,
                    color_transform: d_cx,
                    ratio: d_ratio,
                    name: d_name
                        .as_deref()
                        .map(|s| encode_tl_str(s, swf_version, codepage)),
                    clip_depth: None,
                    surface_filter_list: d_filters
                        .as_ref()
                        .map(|fl| fl.iter().map(SwfFilter::from).collect()),
                    blend_mode: d_blend.map(BlendMode::from),
                    bitmap_cache: d_cache.map(u8::from),
                    visible: d_vis.map(u8::from),
                    background_color: d_bg,
                    clip_actions: None,
                })
            } else {
                TypedTag::PlaceObject2(PlaceObject2Tag {
                    is_move: true,
                    depth: d,
                    character_id: None,
                    matrix: d_matrix,
                    color_transform: d_cx,
                    ratio: d_ratio,
                    name: d_name
                        .as_deref()
                        .map(|s| encode_tl_str(s, swf_version, codepage)),
                    clip_depth: None,
                    clip_actions: None,
                })
            };
            out.push(alloc(move_tag));
        }
    }
}
