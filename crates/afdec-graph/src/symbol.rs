//! Unified Prefab View (`SymbolCard`), static text glyph reconstruction, lightweight bitmap header
//! dimension parsing, recursive transformed bounds union, and deterministic `blake3` symbol hashing
//! (`docs/spec/02` §3).

use crate::movie::MovieSnapshot;
use crate::xref::{XrefEdgeKind, XrefGraph, XrefNodeId};
use afdec_core::{
    AfdecUri, CharacterId, CodeUri, Matrix2D, MovieId, Rect, Rgba, SymbolUri, Twips,
};
use afdec_swf::tag::{DefineButton2Tag, DefineButtonTag, DefineEditTextTag, DefineTextTag, OpaqueTagMeta};
use afdec_swf::{TagPayload, TypedTag};
use rustc_hash::{FxHashMap, FxHashSet};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Complete 13-variant symbol taxonomy (`docs/spec/02` §3).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum SymbolKind {
    Stage,
    Sprite,
    Button,
    Shape,
    MorphShape,
    EditText,
    StaticText,
    Bitmap,
    Sound,
    Font,
    BinaryData,
    Video,
    ImportedExternal,
}

/// Cross-SWF `ImportAssets` / `ImportAssets2` reference metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ExternalImportRef {
    pub raw_url: String,
    pub export_name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resolved_movie: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resolved_symbol_uri: Option<SymbolUri>,
}

/// Linkage and class binding metadata for a symbol (`docs/spec/02` §3).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct SymbolBindings {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub as3_class: Option<String>,
    pub as2_export_names: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub imported_from: Option<ExternalImportRef>,
}

/// Summary of a child instance placed on a `Stage` / `DefineSprite` timeline or `DefineButton*` state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ChildInstanceSummary {
    pub depth: u16,
    pub character_id: CharacterId,
    pub child_uri: SymbolUri,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub child_kind: Option<SymbolKind>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instance_name: Option<String>,
    pub start_frame: u16,
    pub end_frame: u16,
    pub keyframe_count: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub clip_depth: Option<u16>,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub button_states: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub initial_matrix: Option<Matrix2D>,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub motion_summaries: Vec<String>,
}

/// Summary of `DefineEditText` (dynamic/input) or `DefineText`/`DefineText2` (static) text symbol.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct TextSymbolSummary {
    pub is_dynamic: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub variable_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub initial_text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decoded_text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub font_id: Option<CharacterId>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub font_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub font_height_twips: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text_color: Option<Rgba>,
    pub html: bool,
    pub multiline: bool,
    pub word_wrap: bool,
    pub read_only: bool,
    pub password: bool,
    pub auto_size: bool,
    pub border: bool,
}

/// Role of a code unit attached to a symbol.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AttachedCodeRole {
    DocumentOrSymbolClass,
    As2InitAction,
    FrameScript,
    ClipEvent,
    ButtonCondition,
}

/// Reference to an AVM1 or AVM2 code entrypoint attached to a symbol.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct AttachedCodeRef {
    pub uri: CodeUri,
    pub role: AttachedCodeRole,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frame: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub event: Option<String>,
}

/// Compact peer entry inside [`XrefSummary`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct XrefPeerSummary {
    pub peer: String,
    pub kind: XrefEdgeKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub location_hint: Option<String>,
}

/// Incoming and outgoing cross-reference summary attached to a [`SymbolCard`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct XrefSummary {
    pub incoming_count: usize,
    pub outgoing_count: usize,
    pub incoming: Vec<XrefPeerSummary>,
    pub outgoing: Vec<XrefPeerSummary>,
}

/// Unified component prefab view (`docs/spec/02` §3).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SymbolCard {
    pub uri: SymbolUri,
    pub movie_id: MovieId,
    pub character_id: CharacterId,
    pub kind: SymbolKind,
    /// Deterministic 64-char lowercase `blake3` content fingerprint.
    pub content_hash: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bounds_twips: Option<Rect>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scaling_grid_twips: Option<Rect>,
    pub bindings: SymbolBindings,
    pub children: Vec<ChildInstanceSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text_info: Option<TextSymbolSummary>,
    pub attached_code: Vec<AttachedCodeRef>,
    pub xref_summary: XrefSummary,
}

impl SymbolCard {
    /// Returns `true` if this symbol can be read and authored via `Afdec-VG` (`visual.read_vg` / `visual.write_vg`).
    #[inline]
    pub const fn is_visual_vg_editable(&self) -> bool {
        matches!(
            self.kind,
            SymbolKind::Shape | SymbolKind::MorphShape | SymbolKind::EditText | SymbolKind::Button
        )
    }
}

/// Resolved cross-file import entry used when building [`SymbolCard`] across mounted SWFs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedExternalSymbol {
    pub target_movie: MovieId,
    pub target_alias: String,
    pub target_char_id: CharacterId,
    pub export_name: String,
}

/// Builds a complete [`SymbolCard`] for `(movie, char_id)` with cross-SWF import and Xref resolution.
pub fn build_symbol_card(
    movie: &MovieSnapshot,
    char_id: CharacterId,
    all_movies: &FxHashMap<MovieId, std::sync::Arc<MovieSnapshot>>,
    resolved_imports: &FxHashMap<(MovieId, CharacterId), ResolvedExternalSymbol>,
    xref: &XrefGraph,
    format_node: &impl Fn(&XrefNodeId) -> String,
) -> Option<SymbolCard> {
    let uri = if char_id.is_stage() {
        SymbolUri::stage(&movie.alias)
    } else {
        SymbolUri::from_id(&movie.alias, char_id)
    };

    let kind = if char_id.is_stage() {
        SymbolKind::Stage
    } else {
        movie.symbols.get(&char_id)?.kind
    };

    let scaling_grid_twips = movie.scaling_grids.get(&char_id).copied();

    // 1. Bindings
    let as3_class = movie.as3_symbol_bindings.get(&char_id).cloned();
    let as2_export_names = movie
        .as2_exports
        .get(&char_id)
        .cloned()
        .unwrap_or_default();
    let imported_from = movie.imports.get(&char_id).map(|(raw_url, export_name)| {
        let resolved = resolved_imports.get(&(movie.movie_id, char_id));
        ExternalImportRef {
            raw_url: raw_url.clone(),
            export_name: export_name.clone(),
            resolved_movie: resolved.map(|r| r.target_alias.clone()),
            resolved_symbol_uri: resolved
                .map(|r| SymbolUri::from_id(&r.target_alias, r.target_char_id)),
        }
    });
    let bindings = SymbolBindings {
        as3_class: as3_class.clone(),
        as2_export_names,
        imported_from,
    };

    // 2. Children (Timeline tracks for Stage/Sprite; 4-state records for Button/Button2)
    let mut children = Vec::new();
    let mut attached_code = Vec::new();

    if let Some(all_classes) = movie.as3_all_symbol_bindings.get(&char_id) {
        for cls_name in all_classes {
            attached_code.push(AttachedCodeRef {
                uri: CodeUri::as3(&movie.alias, cls_name, None),
                role: AttachedCodeRole::DocumentOrSymbolClass,
                frame: None,
                event: None,
            });
        }
    } else if let Some(ref cls_name) = as3_class {
        attached_code.push(AttachedCodeRef {
            uri: CodeUri::as3(&movie.alias, cls_name, None),
            role: AttachedCodeRole::DocumentOrSymbolClass,
            frame: None,
            event: None,
        });
    }

    if let Some(tl) = movie.timelines.get(&char_id) {
        for tr in &tl.tracks {
            let child_kind = movie.symbols.get(&tr.character_id).map(|s| s.kind);
            let initial_matrix = tr.keyframes.first().and_then(|k| k.matrix);
            let motion_summaries = tr
                .motion_segments
                .iter()
                .map(|m| m.summary.clone())
                .collect();
            children.push(ChildInstanceSummary {
                depth: tr.depth,
                character_id: tr.character_id,
                child_uri: SymbolUri::from_id(&movie.alias, tr.character_id),
                child_kind,
                instance_name: tr.instance_name.clone(),
                start_frame: tr.start_frame,
                end_frame: tr.end_frame,
                keyframe_count: tr.keyframes.len() as u32,
                clip_depth: tr.clip_depth,
                button_states: Vec::new(),
                initial_matrix,
                motion_summaries,
            });
            for clip_uri in &tr.clip_actions {
                let ev_label = match &clip_uri.target {
                    afdec_core::CodeTarget::As2(
                        afdec_core::As2Target::RootClipEvent { event, .. }
                        | afdec_core::As2Target::SymbolClipEvent { event, .. },
                    ) => Some(event.clone()),
                    _ => None,
                };
                attached_code.push(AttachedCodeRef {
                    uri: clip_uri.clone(),
                    role: AttachedCodeRole::ClipEvent,
                    frame: Some(tr.start_frame),
                    event: ev_label,
                });
            }
        }
        for fs in &tl.frame_scripts {
            attached_code.push(AttachedCodeRef {
                uri: fs.uri.clone(),
                role: AttachedCodeRole::FrameScript,
                frame: Some(fs.frame),
                event: None,
            });
        }
    }

    // 3. Tag-specific inspection (Button children & conditions, EditText / StaticText info, DoInitAction)
    let mut text_info = None;
    if !char_id.is_stage() {
        if let Some(entry) = movie.symbols.get(&char_id) {
            if let Some(slot) = movie.container.tags.get(entry.tag_index) {
                if let TagPayload::Parsed(ref typed) = slot.payload {
                    match &**typed {
                        TypedTag::DefineButton(btn) => {
                            append_button1_children(movie, btn, &mut children);
                            if !btn.actions.is_empty() {
                                attached_code.push(AttachedCodeRef {
                                    uri: CodeUri::as2(
                                        &movie.alias,
                                        afdec_core::As2Target::ButtonCond {
                                            button: char_id,
                                            cond_index: 0,
                                        },
                                    ),
                                    role: AttachedCodeRole::ButtonCondition,
                                    frame: None,
                                    event: Some("release".to_owned()),
                                });
                            }
                        }
                        TypedTag::DefineButton2(btn) => {
                            append_button2_children(movie, btn, &mut children);
                            for (ci, cond) in btn.actions.iter().enumerate() {
                                let ev = afdec_avm1::button_cond::format_names(cond.conditions)
                                    .join(",");
                                attached_code.push(AttachedCodeRef {
                                    uri: CodeUri::as2(
                                        &movie.alias,
                                        afdec_core::As2Target::ButtonCond {
                                            button: char_id,
                                            cond_index: ci as u32,
                                        },
                                    ),
                                    role: AttachedCodeRole::ButtonCondition,
                                    frame: None,
                                    event: Some(ev),
                                });
                            }
                        }
                        TypedTag::DefineEditText(edit) => {
                            text_info = Some(build_edit_text_summary(movie, edit));
                        }
                        TypedTag::DefineText(text) => {
                            text_info = Some(build_static_text_summary(movie, text));
                        }
                        _ => {}
                    }
                }
            }
        }

        // Check DoInitAction attached to this sprite
        let init_target = afdec_core::As2Target::SymbolInit { symbol: char_id };
        if movie.as2_target_to_unit.contains_key(&init_target) {
            attached_code.push(AttachedCodeRef {
                uri: CodeUri::as2(&movie.alias, init_target),
                role: AttachedCodeRole::As2InitAction,
                frame: None,
                event: None,
            });
        }
    }

    // 4. Bounds computation (cycle-guarded recursive union + cross-SWF import fallback)
    let mut visited = FxHashSet::default();
    let bounds_twips = compute_symbol_bounds(
        movie,
        char_id,
        all_movies,
        resolved_imports,
        &mut visited,
    );

    // 5. Xref summary (full peer lists without artificial truncation; DetailProjectable shapes Summary view)
    let node_id = XrefNodeId::Symbol(movie.movie_id, char_id);
    let in_edges = xref.incoming(&node_id);
    let out_edges = xref.outgoing(&node_id);
    let xref_summary = XrefSummary {
        incoming_count: in_edges.len(),
        outgoing_count: out_edges.len(),
        incoming: in_edges
            .iter()
            .map(|e| XrefPeerSummary {
                peer: format_node(&e.from),
                kind: e.kind,
                location_hint: e.location_hint.clone(),
            })
            .collect(),
        outgoing: out_edges
            .iter()
            .map(|e| XrefPeerSummary {
                peer: format_node(&e.to),
                kind: e.kind,
                location_hint: e.location_hint.clone(),
            })
            .collect(),
    };

    // 6. Content hash (precomputed deterministic blake3 hex string)
    let entity_uri: AfdecUri = uri.clone().into();
    let content_hash = movie
        .entity_hashes
        .get(&entity_uri)
        .map(|fp| fp.content_hash.clone())
        .unwrap_or_else(|| compute_symbol_content_hash(movie, char_id));

    Some(SymbolCard {
        uri,
        movie_id: movie.movie_id,
        character_id: char_id,
        kind,
        content_hash,
        bounds_twips,
        scaling_grid_twips,
        bindings,
        children,
        text_info,
        attached_code,
        xref_summary,
    })
}

fn decode_button_states(flags: u8) -> Vec<String> {
    let mut out = Vec::new();
    if (flags & 0x01) != 0 {
        out.push("up".to_owned());
    }
    if (flags & 0x02) != 0 {
        out.push("over".to_owned());
    }
    if (flags & 0x04) != 0 {
        out.push("down".to_owned());
    }
    if (flags & 0x08) != 0 {
        out.push("hit_test".to_owned());
    }
    out
}

fn append_button1_children(
    movie: &MovieSnapshot,
    btn: &DefineButtonTag,
    out: &mut Vec<ChildInstanceSummary>,
) {
    for rec in &btn.characters {
        out.push(ChildInstanceSummary {
            depth: rec.depth,
            character_id: rec.character_id,
            child_uri: SymbolUri::from_id(&movie.alias, rec.character_id),
            child_kind: movie.symbols.get(&rec.character_id).map(|s| s.kind),
            instance_name: None,
            start_frame: 1,
            end_frame: 1,
            keyframe_count: 1,
            clip_depth: None,
            button_states: decode_button_states(rec.flags),
            initial_matrix: Some(rec.matrix),
            motion_summaries: Vec::new(),
        });
    }
}

fn append_button2_children(
    movie: &MovieSnapshot,
    btn: &DefineButton2Tag,
    out: &mut Vec<ChildInstanceSummary>,
) {
    for rec in &btn.characters {
        out.push(ChildInstanceSummary {
            depth: rec.depth,
            character_id: rec.character_id,
            child_uri: SymbolUri::from_id(&movie.alias, rec.character_id),
            child_kind: movie.symbols.get(&rec.character_id).map(|s| s.kind),
            instance_name: None,
            start_frame: 1,
            end_frame: 1,
            keyframe_count: 1,
            clip_depth: None,
            button_states: decode_button_states(rec.flags),
            initial_matrix: Some(rec.matrix),
            motion_summaries: Vec::new(),
        });
    }
}

pub(crate) fn strip_swf_html_to_plain_text(html_src: &str) -> String {
    let mut out = String::with_capacity(html_src.len());
    let bytes = html_src.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'<' {
            if let Some(rel_end) = html_src[i + 1..].find('>') {
                let tag_body = html_src[i + 1..i + 1 + rel_end].trim();
                let tag_lower = tag_body
                    .trim_start_matches('/')
                    .split_whitespace()
                    .next()
                    .unwrap_or("")
                    .trim_end_matches('/')
                    .to_ascii_lowercase();
                if matches!(tag_lower.as_str(), "br" | "p" | "li" | "div") {
                    let is_closing = tag_body.starts_with('/');
                    if tag_lower == "br" || (is_closing && !out.is_empty() && !out.ends_with('\n'))
                    {
                        out.push('\n');
                    }
                }
                i += 1 + rel_end + 1;
                continue;
            }
        } else if bytes[i] == b'&' {
            if let Some(rel_semi) = html_src[i + 1..].find(';') {
                if rel_semi <= 12 {
                    let ent = &html_src[i + 1..i + 1 + rel_semi];
                    let decoded = match ent {
                        "lt" | "LT" => Some('<'),
                        "gt" | "GT" => Some('>'),
                        "amp" | "AMP" => Some('&'),
                        "quot" | "QUOT" => Some('"'),
                        "apos" | "APOS" => Some('\''),
                        "nbsp" | "NBSP" => Some(' '),
                        _ if ent.starts_with("#x") || ent.starts_with("#X") => {
                            u32::from_str_radix(&ent[2..], 16)
                                .ok()
                                .and_then(char::from_u32)
                        }
                        _ if ent.starts_with('#') => {
                            ent[1..].parse::<u32>().ok().and_then(char::from_u32)
                        }
                        _ => None,
                    };
                    if let Some(ch) = decoded {
                        out.push(ch);
                        i += 1 + rel_semi + 1;
                        continue;
                    }
                }
            }
        }
        if let Some(ch) = html_src[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    while out.ends_with('\n') {
        out.pop();
    }
    out
}

pub(crate) fn build_edit_text_summary(
    movie: &MovieSnapshot,
    edit: &DefineEditTextTag,
) -> TextSymbolSummary {
    let var_decoded = movie.decode_swf_string(&edit.variable_name);
    let var_name = (!var_decoded.is_empty()).then_some(var_decoded);
    let initial = edit
        .initial_text
        .as_ref()
        .map(|s| movie.decode_swf_string(s));
    let decoded = match (&initial, edit.html) {
        (Some(raw_html), true) => Some(strip_swf_html_to_plain_text(raw_html)),
        (other, _) => other.clone(),
    };
    let font_name = edit
        .font_id
        .and_then(|fid| movie.font_names.get(&fid).cloned())
        .or_else(|| {
            edit.font_class
                .as_ref()
                .map(|s| movie.decode_swf_string(s))
        });
    TextSymbolSummary {
        is_dynamic: true,
        variable_name: var_name,
        initial_text: initial,
        decoded_text: decoded,
        font_id: edit.font_id,
        font_name,
        font_height_twips: edit.font_height,
        text_color: edit.text_color,
        html: edit.html,
        multiline: edit.multiline,
        word_wrap: edit.word_wrap,
        read_only: edit.read_only,
        password: edit.password,
        auto_size: edit.auto_size,
        border: edit.border,
    }
}

pub(crate) fn build_static_text_summary(
    movie: &MovieSnapshot,
    text: &DefineTextTag,
) -> TextSymbolSummary {
    let mut active_font: Option<CharacterId> = None;
    let mut first_font: Option<CharacterId> = None;
    let mut first_height: Option<u16> = None;
    let mut first_color: Option<Rgba> = None;
    let mut last_y: Option<i16> = None;
    let mut decoded = String::new();

    for rec in &text.records {
        if let Some(fid) = rec.font_id {
            active_font = Some(fid);
            if first_font.is_none() {
                first_font = Some(fid);
            }
        }
        if first_height.is_none() {
            first_height = rec.text_height;
        }
        if first_color.is_none() {
            first_color = rec.color;
        }
        if let Some(y) = rec.y_offset {
            if let Some(py) = last_y {
                if y != py && !decoded.is_empty() && !decoded.ends_with('\n') {
                    decoded.push('\n');
                }
            }
            last_y = Some(y);
        }
        if let Some(fid) = active_font {
            if let Some(code_table) = movie.font_code_tables.get(&fid) {
                let is_legacy_font = movie.font_is_ansi_or_shiftjis.contains(&fid)
                    || movie.container.header.version <= 5;
                for g in &rec.glyphs {
                    if let Some(&code) = code_table.get(g.glyph_index as usize) {
                        if let Some(ch) = movie
                            .legacy_codepage
                            .decode_font_code_u16(code, is_legacy_font)
                        {
                            decoded.push(ch);
                        }
                    }
                }
            }
        }
    }

    let font_name = first_font.and_then(|fid| movie.font_names.get(&fid).cloned());
    TextSymbolSummary {
        is_dynamic: false,
        variable_name: None,
        initial_text: None,
        decoded_text: (!decoded.is_empty()).then_some(decoded),
        font_id: first_font,
        font_name,
        font_height_twips: first_height,
        text_color: first_color,
        html: false,
        multiline: text.records.len() > 1,
        word_wrap: false,
        read_only: true,
        password: false,
        auto_size: false,
        border: false,
    }
}

/// Computes local bounding box in twips for `(movie, char_id)` with cycle protection,
/// DAG diamond memoization, and cross-SWF `ImportAssets` resolution.
pub fn compute_symbol_bounds(
    movie: &MovieSnapshot,
    char_id: CharacterId,
    all_movies: &FxHashMap<MovieId, std::sync::Arc<MovieSnapshot>>,
    resolved_imports: &FxHashMap<(MovieId, CharacterId), ResolvedExternalSymbol>,
    active_stack: &mut FxHashSet<(MovieId, CharacterId)>,
) -> Option<Rect> {
    let mut memo = FxHashMap::default();
    compute_symbol_bounds_inner(
        movie,
        char_id,
        all_movies,
        resolved_imports,
        active_stack,
        &mut memo,
    )
    .0
}

fn compute_symbol_bounds_inner(
    movie: &MovieSnapshot,
    char_id: CharacterId,
    all_movies: &FxHashMap<MovieId, std::sync::Arc<MovieSnapshot>>,
    resolved_imports: &FxHashMap<(MovieId, CharacterId), ResolvedExternalSymbol>,
    active_stack: &mut FxHashSet<(MovieId, CharacterId)>,
    memo: &mut FxHashMap<(MovieId, CharacterId), Option<Rect>>,
) -> (Option<Rect>, bool) {
    let key = (movie.movie_id, char_id);
    if let Some(&cached) = memo.get(&key) {
        return (cached, false);
    }
    if !active_stack.insert(key) {
        // True recursion cycle detected; break cycle without caching a cycle-tainted partial bound.
        return (None, true);
    }

    let (res, hit_cycle) = compute_symbol_bounds_uncached(
        movie,
        char_id,
        all_movies,
        resolved_imports,
        active_stack,
        memo,
    );
    active_stack.remove(&key);
    if !hit_cycle {
        memo.insert(key, res);
    }
    (res, hit_cycle)
}

fn compute_symbol_bounds_uncached(
    movie: &MovieSnapshot,
    char_id: CharacterId,
    all_movies: &FxHashMap<MovieId, std::sync::Arc<MovieSnapshot>>,
    resolved_imports: &FxHashMap<(MovieId, CharacterId), ResolvedExternalSymbol>,
    active_stack: &mut FxHashSet<(MovieId, CharacterId)>,
    memo: &mut FxHashMap<(MovieId, CharacterId), Option<Rect>>,
) -> (Option<Rect>, bool) {
    if char_id.is_stage() {
        return (Some(movie.container.header.frame_size), false);
    }

    let Some(entry) = movie.symbols.get(&char_id) else {
        return (None, false);
    };
    let Some(slot) = movie.container.tags.get(entry.tag_index) else {
        return (None, false);
    };
    let raw = movie.container.raw.as_slice();

    match &slot.payload {
        TagPayload::Parsed(typed) => match &**typed {
            TypedTag::DefineShape(s) => (Some(s.shape_bounds), false),
            TypedTag::DefineMorphShape(m) => (Some(m.start_bounds.union(m.end_bounds)), false),
            TypedTag::DefineEditText(e) => (Some(e.bounds), false),
            TypedTag::DefineText(t) => (Some(t.bounds), false),
            TypedTag::DefineBitsLossless(b) => (
                Some(Rect::from_xywh(
                    Twips::ZERO,
                    Twips::ZERO,
                    Twips(i32::from(b.width).saturating_mul(Twips::PER_PIXEL)),
                    Twips(i32::from(b.height).saturating_mul(Twips::PER_PIXEL)),
                )),
                false,
            ),
            TypedTag::DefineBits(b) => (parse_image_header_rect(b.jpeg_data.as_slice(raw)), false),
            TypedTag::DefineBitsJpeg2(b) => {
                (parse_image_header_rect(b.image_data.as_slice(raw)), false)
            }
            TypedTag::DefineBitsJpeg3(b) => {
                (parse_image_header_rect(b.image_data.as_slice(raw)), false)
            }
            TypedTag::DefineBitsJpeg4(b) => {
                (parse_image_header_rect(b.image_data.as_slice(raw)), false)
            }
            TypedTag::DefineButton(btn) => {
                let mut acc: Option<Rect> = None;
                let mut any_cycle = false;
                for rec in &btn.characters {
                    let (cb_opt, cyc) = compute_symbol_bounds_inner(
                        movie,
                        rec.character_id,
                        all_movies,
                        resolved_imports,
                        active_stack,
                        memo,
                    );
                    any_cycle |= cyc;
                    if let Some(cb) = cb_opt {
                        let tb = transform_rect(&rec.matrix, cb);
                        acc = Some(acc.map_or(tb, |a| a.union(tb)));
                    }
                }
                (acc, any_cycle)
            }
            TypedTag::DefineButton2(btn) => {
                let mut acc: Option<Rect> = None;
                let mut any_cycle = false;
                for rec in &btn.characters {
                    let (cb_opt, cyc) = compute_symbol_bounds_inner(
                        movie,
                        rec.character_id,
                        all_movies,
                        resolved_imports,
                        active_stack,
                        memo,
                    );
                    any_cycle |= cyc;
                    if let Some(cb) = cb_opt {
                        let tb = transform_rect(&rec.matrix, cb);
                        acc = Some(acc.map_or(tb, |a| a.union(tb)));
                    }
                }
                (acc, any_cycle)
            }
            TypedTag::DefineSprite(_) => {
                let Some(tl) = movie.timelines.get(&char_id) else {
                    return (None, false);
                };
                let mut acc: Option<Rect> = None;
                let mut any_cycle = false;
                for tr in &tl.tracks {
                    if tr.character_id.is_stage() {
                        continue;
                    }
                    let (cb_opt, cyc) = compute_symbol_bounds_inner(
                        movie,
                        tr.character_id,
                        all_movies,
                        resolved_imports,
                        active_stack,
                        memo,
                    );
                    any_cycle |= cyc;
                    if let Some(cb) = cb_opt {
                        let mat = tr
                            .keyframes
                            .first()
                            .and_then(|k| k.matrix)
                            .unwrap_or(Matrix2D::IDENTITY);
                        let tb = transform_rect(&mat, cb);
                        acc = Some(acc.map_or(tb, |a| a.union(tb)));
                    }
                }
                (acc, any_cycle)
            }
            TypedTag::ImportAssets(_) => {
                let Some(resolved) = resolved_imports.get(&(movie.movie_id, char_id)) else {
                    return (None, false);
                };
                let Some(target_movie) = all_movies.get(&resolved.target_movie) else {
                    return (None, false);
                };
                compute_symbol_bounds_inner(
                    target_movie,
                    resolved.target_char_id,
                    all_movies,
                    resolved_imports,
                    active_stack,
                    memo,
                )
            }
            _ => (None, false),
        },
        TagPayload::Opaque { span, owned, .. } => {
            let bytes = owned.as_deref().unwrap_or_else(|| span.slice(raw));
            let rect = match OpaqueTagMeta::inspect(slot.code, bytes) {
                Some(OpaqueTagMeta::DefineVideoStream { width, height, .. }) => {
                    Some(Rect::from_xywh(
                        Twips::ZERO,
                        Twips::ZERO,
                        Twips(i32::from(width).saturating_mul(Twips::PER_PIXEL)),
                        Twips(i32::from(height).saturating_mul(Twips::PER_PIXEL)),
                    ))
                }
                _ => None,
            };
            (rect, false)
        }
    }
}

fn transform_rect(m: &Matrix2D, r: Rect) -> Rect {
    let corners = [
        m.transform_point(r.x_min, r.y_min),
        m.transform_point(r.x_max, r.y_min),
        m.transform_point(r.x_min, r.y_max),
        m.transform_point(r.x_max, r.y_max),
    ];
    let mut x_min = corners[0].0.0;
    let mut x_max = corners[0].0.0;
    let mut y_min = corners[0].1.0;
    let mut y_max = corners[0].1.0;
    for &(x, y) in &corners[1..] {
        x_min = x_min.min(x.0);
        x_max = x_max.max(x.0);
        y_min = y_min.min(y.0);
        y_max = y_max.max(y.0);
    }
    Rect::new(Twips(x_min), Twips(x_max), Twips(y_min), Twips(y_max))
}

/// Fast zero-allocation PNG IHDR / GIF / JPEG SOF dimension parser returning twips [`Rect`].
fn parse_image_header_rect(bytes: &[u8]) -> Option<Rect> {
    // PNG signature + IHDR
    if bytes.len() >= 24 && &bytes[0..8] == b"\x89PNG\r\n\x1a\n" {
        let w = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]) as i32;
        let h = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]) as i32;
        return Some(Rect::from_xywh(
            Twips::ZERO,
            Twips::ZERO,
            Twips(w.saturating_mul(Twips::PER_PIXEL)),
            Twips(h.saturating_mul(Twips::PER_PIXEL)),
        ));
    }
    // GIF87a / GIF89a
    if bytes.len() >= 10 && (&bytes[0..6] == b"GIF87a" || &bytes[0..6] == b"GIF89a") {
        let w = i32::from(u16::from_le_bytes([bytes[6], bytes[7]]));
        let h = i32::from(u16::from_le_bytes([bytes[8], bytes[9]]));
        return Some(Rect::from_xywh(
            Twips::ZERO,
            Twips::ZERO,
            Twips(w.saturating_mul(Twips::PER_PIXEL)),
            Twips(h.saturating_mul(Twips::PER_PIXEL)),
        ));
    }
    // JPEG (skip optional erroneous SWF 4-byte `FF D9 FF D8` prefix)
    let start = if bytes.len() >= 6 && &bytes[0..4] == b"\xFF\xD9\xFF\xD8" {
        4
    } else {
        0
    };
    let data = &bytes[start..];
    if data.len() < 4 || data[0] != 0xFF || data[1] != 0xD8 {
        return None;
    }
    let mut i = 2usize;
    while i + 4 < data.len() {
        if data[i] != 0xFF {
            i += 1;
            continue;
        }
        while i < data.len() && data[i] == 0xFF {
            i += 1;
        }
        if i >= data.len() {
            break;
        }
        let marker = data[i];
        i += 1;
        if marker == 0xD9 || marker == 0xDA {
            break;
        }
        if (0xD0..=0xD8).contains(&marker) || marker == 0x01 {
            continue;
        }
        if i + 2 > data.len() {
            break;
        }
        let seg_len = usize::from(u16::from_be_bytes([data[i], data[i + 1]]));
        if seg_len < 2 || i + seg_len > data.len() {
            break;
        }
        // SOF0..SOF3, SOF5..SOF7, SOF9..SOF11, SOF13..SOF15
        let is_sof = matches!(
            marker,
            0xC0..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF
        );
        if is_sof && seg_len >= 7 {
            let h = i32::from(u16::from_be_bytes([data[i + 3], data[i + 4]]));
            let w = i32::from(u16::from_be_bytes([data[i + 5], data[i + 6]]));
            return Some(Rect::from_xywh(
                Twips::ZERO,
                Twips::ZERO,
                Twips(w.saturating_mul(Twips::PER_PIXEL)),
                Twips(h.saturating_mul(Twips::PER_PIXEL)),
            ));
        }
        i += seg_len;
    }
    None
}

/// Computes a deterministic 64-hex `blake3` fingerprint for `char_id` (or Stage `0`) in `movie`.
pub fn compute_symbol_content_hash(movie: &MovieSnapshot, char_id: CharacterId) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"afdec.symbol.v1:");
    hasher.update(&char_id.0.to_le_bytes());

    let raw = movie.container.raw.as_slice();
    if char_id.is_stage() {
        hasher.update(b"stage.v2:");
        hasher.update(&[movie.container.header.version]);
        hasher.update(&movie.container.header.frame_rate_fixed8.to_le_bytes());
        for slot in &movie.container.tags {
            if let TagPayload::Parsed(tag) = &slot.payload {
                if let TypedTag::SetBackgroundColor(rgb) = tag.as_ref() {
                    hasher.update(&[rgb.r, rgb.g, rgb.b]);
                    break;
                }
            }
        }
        hasher.update(&movie.container.header.frame_size.x_min.0.to_le_bytes());
        hasher.update(&movie.container.header.frame_size.x_max.0.to_le_bytes());
        hasher.update(&movie.container.header.frame_size.y_min.0.to_le_bytes());
        hasher.update(&movie.container.header.frame_size.y_max.0.to_le_bytes());
        hasher.update(&movie.container.header.frame_count.to_le_bytes());
        if let Some(tl) = movie.timelines.get(&CharacterId::STAGE) {
            hash_timeline_canonical(&mut hasher, tl);
        }
    } else if let Some(entry) = movie.symbols.get(&char_id) {
        if let Some(slot) = movie.container.tags.get(entry.tag_index) {
            hasher.update(&slot.code.to_le_bytes());
            if !slot.needs_reencode() {
                if let Some(orig) = slot.origin {
                    hasher.update(orig.body_span.slice(raw));
                }
            } else {
                match &slot.payload {
                    TagPayload::Opaque { span, owned, .. } => {
                        let b = owned.as_deref().unwrap_or_else(|| span.slice(raw));
                        hasher.update(b);
                    }
                    TagPayload::Parsed(typed) => {
                        let mut tmp = Vec::new();
                        let _ = afdec_swf::tag::encode::encode_typed_tag_body(
                            typed,
                            raw,
                            movie.container.header.version,
                            &mut tmp,
                        );
                        hasher.update(&tmp);
                    }
                }
            }
        }
    }

    if let Some(grid) = movie.scaling_grids.get(&char_id) {
        hasher.update(b"grid:");
        hasher.update(&grid.x_min.0.to_le_bytes());
        hasher.update(&grid.x_max.0.to_le_bytes());
        hasher.update(&grid.y_min.0.to_le_bytes());
        hasher.update(&grid.y_max.0.to_le_bytes());
    }
    if let Some(cls) = movie.as3_symbol_bindings.get(&char_id) {
        hasher.update(b"as3:");
        hasher.update(cls.as_bytes());
    }
    if let Some(exps) = movie.as2_exports.get(&char_id) {
        hasher.update(b"exp:");
        for e in exps {
            hasher.update(e.as_bytes());
            hasher.update(&[0]);
        }
    }
    if let Some((url, name)) = movie.imports.get(&char_id) {
        hasher.update(b"imp:");
        hasher.update(url.as_bytes());
        hasher.update(&[0]);
        hasher.update(name.as_bytes());
    }
    if !char_id.is_stage() {
        let init_target = afdec_core::As2Target::SymbolInit { symbol: char_id };
        if let Some(&uid) = movie.as2_target_to_unit.get(&init_target) {
            if let Some(unit) = movie.as2_units.get(uid.0 as usize) {
                hasher.update(b"init:");
                hasher.update(unit.content_hash.as_bytes());
            }
        }
    }

    hasher.finalize().to_hex().to_string()
}

fn hash_json_or_debug_into<T: Serialize + std::fmt::Debug>(hasher: &mut blake3::Hasher, val: &T) {
    if serde_json::to_writer(&mut *hasher, val).is_err() {
        use std::io::Write;
        let _ = write!(hasher, "nonfinite_json_fallback:{val:?}");
    }
}

fn hash_timeline_canonical(hasher: &mut blake3::Hasher, tl: &crate::timeline::TimelineModel) {
    // Stream only the persisted timeline properties, excluding transient slot/track
    // IDs and inferred motion segments. TrackKeyframe is a fixed-order struct, so new
    // serializable effects automatically participate in diffs without a second field list.
    hasher.update(&tl.frame_count.to_le_bytes());
    hash_json_or_debug_into(hasher, &tl.labels);
    for tr in &tl.tracks {
        hash_json_or_debug_into(
            hasher,
            &(
                tr.depth,
                tr.character_id,
                &tr.class_name,
                tr.has_image,
                &tr.instance_name,
                tr.start_frame,
                tr.end_frame,
                tr.clip_depth,
                &tr.keyframes,
            ),
        );
    }
}
