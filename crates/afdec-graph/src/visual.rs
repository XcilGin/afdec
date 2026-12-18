//! Seamless Layer 1 <-> Layer 3 (`afdec-graph` <-> `afdec-vg`) visual asset read/write bridge,
//! linking `SymbolCard`, `DefineScalingGrid`, cross-SWF `ImportAssets`, and atomic CoW SWF patching.

use crate::error::GraphError;
use crate::movie::{MovieSnapshot, SymbolEntry};
use crate::symbol::{compute_symbol_bounds, SymbolCard, SymbolKind};
use crate::workspace::WorkspaceGraph;
use crate::xref::{extract_var_leaf, norm_lookup_key, XrefDepKey, XrefNodeId};
use afdec_core::{CharacterId, Rect, RectPx, SymbolUri};
use afdec_swf::{tag_code, verify_container, TagPayload, TagSlot, TypedTag};
use afdec_vg::{
    compile_button_spec, emit_edit_text_spec, emit_morph_shape_spec, emit_shape_spec,
    extract_button1_spec, extract_button2_spec, extract_edit_text_spec, extract_morph_shape_spec,
    extract_shape_spec, shape_to_svg, svg_to_shape, CoordUnit, ShapeEmitOptions, VisualAssetSpec,
};
use rustc_hash::FxHashSet;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Wire/authoring format for `visual.read_vg` and `visual.write_vg` (`docs/spec/05` §4.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum VgFormat {
    #[default]
    AfdecVg,
    Svg,
}

/// Structured output of [`WorkspaceGraph::read_vg_formatted`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct VisualReadOutput {
    pub uri: SymbolUri,
    pub format: VgFormat,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spec: Option<VisualAssetSpec>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub svg: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bounds_px: Option<RectPx>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scaling_grid_px: Option<RectPx>,
}

/// Structured output of [`WorkspaceGraph::write_vg`] / [`WorkspaceGraph::write_svg`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct VisualWriteOutput {
    pub uri: SymbolUri,
    pub character_id: CharacterId,
    pub bounds_px: RectPx,
    pub quad_curve_count: usize,
    pub synthesized_helper_ids: Vec<CharacterId>,
}

impl WorkspaceGraph {
    /// Extracts the [`VisualAssetSpec`] (`Shape`, `MorphShape`, `EditText`, or `SimpleButton`)
    /// for `uri`, transparently resolving cross-SWF `ImportAssets` and attaching `DefineScalingGrid`.
    pub fn read_vg(&self, uri: &SymbolUri) -> Result<VisualAssetSpec, GraphError> {
        let movie = self.movie_by_alias(&uri.movie)?;
        let char_id = movie.resolve_symbol_target(&uri.target)?;
        self.read_vg_by_id(movie, char_id)
    }

    /// Extracts [`VisualAssetSpec`] directly from an already-retrieved [`SymbolCard`].
    pub fn read_card_vg(&self, card: &SymbolCard) -> Result<VisualAssetSpec, GraphError> {
        let movie = self
            .movies
            .get(&card.movie_id)
            .ok_or_else(|| GraphError::UriNotFound {
                uri: card.uri.to_string(),
                suggestions: Vec::new(),
            })?;
        self.read_vg_by_id(movie, card.character_id)
    }

    /// Reads a visual symbol in either `AfdecVg` or `Svg` format with bounding-box & scaling-grid metadata.
    pub fn read_vg_formatted(
        &self,
        uri: &SymbolUri,
        format: VgFormat,
    ) -> Result<VisualReadOutput, GraphError> {
        let movie = self.movie_by_alias(&uri.movie)?;
        let char_id = movie.resolve_symbol_target(&uri.target)?;
        let spec = self.read_vg_by_id(movie, char_id)?;

        let mut visited = FxHashSet::default();
        let bounds_px = compute_symbol_bounds(
            movie,
            char_id,
            &self.movies,
            &self.resolved_imports,
            &mut visited,
        )
        .map(RectPx::from_rect_twips);
        let scaling_grid_px = movie
            .scaling_grids
            .get(&char_id)
            .copied()
            .map(RectPx::from_rect_twips);

        match format {
            VgFormat::AfdecVg => Ok(VisualReadOutput {
                uri: uri.clone(),
                format,
                spec: Some(spec),
                svg: None,
                bounds_px,
                scaling_grid_px,
            }),
            VgFormat::Svg => match &spec {
                VisualAssetSpec::Shape(shape_spec) => {
                    let svg = shape_to_svg(shape_spec, bounds_px);
                    Ok(VisualReadOutput {
                        uri: uri.clone(),
                        format,
                        spec: None,
                        svg: Some(svg),
                        bounds_px,
                        scaling_grid_px,
                    })
                }
                _ => Err(GraphError::InvalidOperation(format!(
                    "SVG export is supported for Shape symbols; `{uri}` is not a Shape"
                ))),
            },
        }
    }

    fn read_vg_by_id<'a>(
        &'a self,
        mut movie: &'a MovieSnapshot,
        mut char_id: CharacterId,
    ) -> Result<VisualAssetSpec, GraphError> {
        let mut seen = FxHashSet::default();
        while let Some(ext) = self.resolved_imports.get(&(movie.movie_id, char_id)) {
            if !seen.insert((movie.movie_id, char_id)) {
                return Err(GraphError::TopologyViolation(format!(
                    "cyclic ImportAssets chain at `{}`",
                    SymbolUri::from_id(&movie.alias, char_id)
                )));
            }
            let Some(target) = self.movies.get(&ext.target_movie) else {
                break;
            };
            movie = target;
            char_id = ext.target_char_id;
        }

        let entry = movie
            .symbols
            .get(&char_id)
            .ok_or_else(|| GraphError::UriNotFound {
                uri: SymbolUri::from_id(&movie.alias, char_id).to_string(),
                suggestions: Vec::new(),
            })?;
        let slot = movie
            .container
            .tags
            .get(entry.tag_index)
            .ok_or_else(|| GraphError::TopologyViolation("symbol tag index out of bounds".to_owned()))?;
        let raw = movie.container.raw.as_slice();
        let grid = movie.scaling_grids.get(&char_id).copied();

        match &slot.payload {
            TagPayload::Parsed(typed) => match &**typed {
                TypedTag::DefineShape(tag) => Ok(VisualAssetSpec::Shape(extract_shape_spec(
                    tag,
                    raw,
                    grid,
                    CoordUnit::Px,
                )?)),
                TypedTag::DefineMorphShape(tag) => Ok(VisualAssetSpec::MorphShape(
                    extract_morph_shape_spec(tag, raw, CoordUnit::Px)?,
                )),
                TypedTag::DefineEditText(tag) => {
                    Ok(VisualAssetSpec::EditText(extract_edit_text_spec(tag)))
                }
                TypedTag::DefineButton(tag) => {
                    Ok(VisualAssetSpec::SimpleButton(extract_button1_spec(tag)))
                }
                TypedTag::DefineButton2(tag) => {
                    Ok(VisualAssetSpec::SimpleButton(extract_button2_spec(tag)))
                }
                _ => Err(GraphError::InvalidOperation(format!(
                    "symbol `{}` (kind {:?}) is not a Shape, MorphShape, EditText, or Button",
                    SymbolUri::from_id(&movie.alias, char_id),
                    entry.kind
                ))),
            },
            TagPayload::Opaque { .. } => Err(GraphError::InvalidOperation(format!(
                "opaque symbol `{}` cannot be extracted to Afdec-VG",
                SymbolUri::from_id(&movie.alias, char_id)
            ))),
        }
    }

    /// Creates or updates a visual symbol from an SVG document string (`visual.write_vg` `format: "svg"`).
    pub fn write_svg(
        &mut self,
        movie_alias: &str,
        target_uri: Option<&SymbolUri>,
        svg_xml: &str,
        planar_weld: bool,
    ) -> Result<VisualWriteOutput, GraphError> {
        let shape_spec = svg_to_shape(svg_xml)?;
        self.write_vg(
            movie_alias,
            target_uri,
            &VisualAssetSpec::Shape(shape_spec),
            planar_weld,
        )
    }

    /// Creates or updates a visual symbol (`Shape`, `MorphShape`, `EditText`, `SimpleButton`)
    /// atomically via CoW snapshot mutation, enforcing SWF Define-Before-Use, auto-synthesizing
    /// omitted button `hit` states, verifying the resulting container, and hot-updating `XrefGraph`.
    pub fn write_vg(
        &mut self,
        movie_alias: &str,
        target_uri: Option<&SymbolUri>,
        spec: &VisualAssetSpec,
        planar_weld: bool,
    ) -> Result<VisualWriteOutput, GraphError> {
        let mid = match target_uri {
            Some(uri) => self.movie_id_by_alias(&uri.movie)?,
            None => self.movie_id_by_alias(movie_alias)?,
        };
        let movie_arc = self
            .movies
            .get(&mid)
            .ok_or_else(|| GraphError::UriNotFound {
                uri: format!("swf://{movie_alias}"),
                suggestions: Vec::new(),
            })?
            .clone();

        let existing_char_id = match target_uri {
            Some(uri) => Some(movie_arc.resolve_symbol_target(&uri.target)?),
            None => None,
        };

        let new_kind = match spec {
            VisualAssetSpec::Shape(_) => SymbolKind::Shape,
            VisualAssetSpec::MorphShape(_) => SymbolKind::MorphShape,
            VisualAssetSpec::EditText(_) => SymbolKind::EditText,
            VisualAssetSpec::SimpleButton(_) => SymbolKind::Button,
        };
        if let Some(cid) = existing_char_id {
            if movie_arc.symbols.get(&cid).map(|s| s.kind) != Some(new_kind) {
                return Err(GraphError::InvalidOperation(format!(
                    "visual replacement requires an existing {new_kind:?} at CharacterId({cid})"
                )));
            }
        }
        let mut working = (*movie_arc).clone();
        let swf_version = working.container.header.version.max(8);

        let char_id = match existing_char_id {
            Some(cid) => cid,
            None => working.container.allocator.allocate().ok_or_else(|| {
                GraphError::TopologyViolation("CharacterIdAllocator exhausted (65535)".to_owned())
            })?,
        };

        let mut quad_curve_count = 0usize;
        let mut synthesized_helper_ids: Vec<CharacterId> = Vec::new();
        let bounds_twips: Rect;
        let mut new_scaling_grid: Option<Option<Rect>> = None;

        match spec {
            VisualAssetSpec::Shape(shape_spec) => {
                let opts = ShapeEmitOptions {
                    planar_weld,
                    swf_version,
                    ..ShapeEmitOptions::default()
                };
                let emitted = emit_shape_spec(char_id, shape_spec, &opts)?;
                quad_curve_count = emitted.quad_curve_count;
                bounds_twips = emitted.tag.shape_bounds;
                new_scaling_grid = Some(emitted.scaling_grid.map(|g| g.splitter));

                let deps = emitted.tag.initial_bitmap_refs.clone();
                upsert_symbol_tag(
                    &mut working,
                    char_id,
                    TypedTag::DefineShape(emitted.tag),
                    &deps,
                    &[],
                )?;
            }
            VisualAssetSpec::MorphShape(morph_spec) => {
                let tag = emit_morph_shape_spec(char_id, morph_spec, swf_version >= 8)?;
                bounds_twips = tag.start_bounds.union(tag.end_bounds);
                let deps = tag.initial_bitmap_refs.clone();
                upsert_symbol_tag(
                    &mut working,
                    char_id,
                    TypedTag::DefineMorphShape(tag),
                    &deps,
                    &[],
                )?;
            }
            VisualAssetSpec::EditText(edit_spec) => {
                let tag = emit_edit_text_spec(char_id, edit_spec);
                bounds_twips = tag.bounds;
                let deps: Vec<CharacterId> = tag.font_id.into_iter().collect();
                let var_raw = tag.variable_name.as_str().trim().to_owned();
                upsert_symbol_tag(
                    &mut working,
                    char_id,
                    TypedTag::DefineEditText(tag),
                    &deps,
                    &[],
                )?;
                working.edit_text_vars.retain(|(cid, _, _)| *cid != char_id);
                if !var_raw.is_empty() {
                    let leaf = extract_var_leaf(&var_raw).to_owned();
                    if !leaf.is_empty() {
                        working.edit_text_vars.push((char_id, var_raw, leaf));
                    }
                }
            }
            VisualAssetSpec::SimpleButton(btn_spec) => {
                // Preserve existing AVM1 ButtonCondAction scripts if updating an existing DefineButton2
                let existing_actions = existing_char_id
                    .and_then(|cid| working.symbols.get(&cid))
                    .and_then(|ent| working.container.tags.get(ent.tag_index))
                    .and_then(|slot| match &slot.payload {
                        TagPayload::Parsed(t) => match &**t {
                            TypedTag::DefineButton2(b) => Some(b.actions.clone()),
                            _ => None,
                        },
                        _ => None,
                    })
                    .unwrap_or_default();

                let movies_ref = &self.movies;
                let imports_ref = &self.resolved_imports;
                let snap_ref = &movie_arc;
                let resolve_bounds = |child_cid: CharacterId| -> Option<Rect> {
                    let mut visited = FxHashSet::default();
                    compute_symbol_bounds(
                        snap_ref,
                        child_cid,
                        movies_ref,
                        imports_ref,
                        &mut visited,
                    )
                };
                let mut alloc_err = false;
                let alloc_id = || -> CharacterId {
                    working.container.allocator.allocate().unwrap_or_else(|| {
                        alloc_err = true;
                        CharacterId(0)
                    })
                };
                let compiled = compile_button_spec(
                    char_id,
                    btn_spec,
                    existing_actions,
                    resolve_bounds,
                    alloc_id,
                )?;
                if alloc_err {
                    return Err(GraphError::TopologyViolation(
                        "CharacterIdAllocator exhausted while synthesizing button hit shape"
                            .to_owned(),
                    ));
                }

                let mut union_b: Option<Rect> = None;
                for hs in &compiled.helper_shapes {
                    synthesized_helper_ids.push(hs.id);
                    union_b = Some(union_b.map_or(hs.shape_bounds, |a| a.union(hs.shape_bounds)));
                }
                let mut deps: Vec<CharacterId> = compiled
                    .button
                    .characters
                    .iter()
                    .map(|c| c.character_id)
                    .filter(|cid| !synthesized_helper_ids.contains(cid))
                    .collect();
                deps.sort_unstable();
                deps.dedup();
                for rec in &compiled.button.characters {
                    if let Some(cb) = resolve_bounds(rec.character_id) {
                        let corners = [
                            rec.matrix.transform_point(cb.x_min, cb.y_min),
                            rec.matrix.transform_point(cb.x_max, cb.y_min),
                            rec.matrix.transform_point(cb.x_min, cb.y_max),
                            rec.matrix.transform_point(cb.x_max, cb.y_max),
                        ];
                        let x0 = corners.iter().map(|p| p.0.0).min().unwrap_or(0);
                        let x1 = corners.iter().map(|p| p.0.0).max().unwrap_or(0);
                        let y0 = corners.iter().map(|p| p.1.0).min().unwrap_or(0);
                        let y1 = corners.iter().map(|p| p.1.0).max().unwrap_or(0);
                        let tb = Rect::new(
                            afdec_core::Twips(x0),
                            afdec_core::Twips(x1),
                            afdec_core::Twips(y0),
                            afdec_core::Twips(y1),
                        );
                        union_b = Some(union_b.map_or(tb, |a| a.union(tb)));
                    }
                }
                bounds_twips = union_b.unwrap_or_default();

                let helper_tags: Vec<TypedTag> = compiled
                    .helper_shapes
                    .into_iter()
                    .map(TypedTag::DefineShape)
                    .collect();
                upsert_symbol_tag(
                    &mut working,
                    char_id,
                    TypedTag::DefineButton2(compiled.button),
                    &deps,
                    &helper_tags,
                )?;
            }
        }

        // Synchronize DefineScalingGrid if Shape updated
        if let Some(grid_opt) = new_scaling_grid {
            sync_scaling_grid(&mut working, char_id, grid_opt);
        }

        // Re-sync symbol table tag indices & register newly created symbols/helpers
        reindex_symbol_entries(&mut working, char_id, new_kind, &synthesized_helper_ids);

        // Enforce transitive Define-Before-Use topological order before verifying container
        working.ensure_define_before_use(char_id)?;

        // Mandatory Layer 0 static topology verification before committing
        let report = verify_container(&working.container, &working.alias);
        if !report.ok {
            return Err(GraphError::VerificationFailed { report });
        }

        working.refresh_symbol_hash(char_id);
        for &hid in &synthesized_helper_ids {
            working.refresh_symbol_hash(hid);
        }

        let alias = working.alias.clone();
        let case_insensitive = working.container.header.version <= 6;
        let old_text_vars: Vec<(String, String)> = movie_arc
            .edit_text_vars
            .iter()
            .filter(|(cid, _, _)| *cid == char_id)
            .map(|(_, r, l)| (r.clone(), l.clone()))
            .collect();
        let new_text_vars: Vec<(String, String)> = working
            .edit_text_vars
            .iter()
            .filter(|(cid, _, _)| *cid == char_id)
            .map(|(_, r, l)| (r.clone(), l.clone()))
            .collect();
        let mut dep_keys = Vec::new();
        if old_text_vars != new_text_vars {
            for (raw_var, leaf) in old_text_vars.iter().chain(new_text_vars.iter()) {
                if !raw_var.is_empty() {
                    dep_keys.push(XrefDepKey::MovieTextVar(
                        mid,
                        norm_lookup_key(raw_var, case_insensitive),
                    ));
                }
                if !leaf.is_empty() {
                    dep_keys.push(XrefDepKey::MovieTextVar(
                        mid,
                        norm_lookup_key(leaf, case_insensitive),
                    ));
                }
            }
        }
        let mut explicit_owners = Vec::with_capacity(1 + synthesized_helper_ids.len());
        explicit_owners.push(XrefNodeId::Symbol(mid, char_id));
        for &hid in &synthesized_helper_ids {
            explicit_owners.push(XrefNodeId::Symbol(mid, hid));
        }

        let updated_arc = Arc::new(working);
        self.movies.insert(mid, updated_arc);
        self.refresh_dependent_xref_owners(&dep_keys, &explicit_owners, &[]);

        Ok(VisualWriteOutput {
            uri: SymbolUri::from_id(alias, char_id),
            character_id: char_id,
            bounds_px: bounds_twips.to_px(),
            quad_curve_count,
            synthesized_helper_ids,
        })
    }
}

fn upsert_symbol_tag(
    working: &mut MovieSnapshot,
    char_id: CharacterId,
    new_tag: TypedTag,
    deps: &[CharacterId],
    helper_tags_before: &[TypedTag],
) -> Result<(), GraphError> {
    if let Some(entry) = working.symbols.get(&char_id).copied() {
        for (target_idx, helper) in (entry.tag_index..).zip(helper_tags_before.iter()) {
            let sid = working.container.next_root_slot_id();
            let slot = TagSlot::new_parsed(sid, helper.clone());
            working
                .container
                .insert_tag_respecting_clusters(target_idx, slot);
        }
        // Re-locate slot by slot_id in case cluster retreat shifted indices
        let actual_idx = working
            .container
            .tags
            .iter()
            .position(|s| s.slot_id == entry.slot_id)
            .ok_or_else(|| {
                GraphError::TopologyViolation(format!(
                    "symbol CharacterId({}) slot vanished during update",
                    char_id.0
                ))
            })?;
        working.container.tags[actual_idx].set_parsed(new_tag);
        Ok(())
    } else {
        // Compute earliest valid insertion index after all dependencies and before first ShowFrame/End
        let mut min_after_deps = 0usize;
        for &dep in deps {
            if let Some(pos) = working
                .container
                .tags
                .iter()
                .position(|s| s.defined_ids().contains(&dep))
            {
                min_after_deps = min_after_deps.max(pos + 1);
            }
        }
        let first_show = working
            .container
            .tags
            .iter()
            .position(|s| s.code == tag_code::SHOW_FRAME)
            .unwrap_or_else(|| working.container.tags.len().saturating_sub(1));
        let mut insert_idx = first_show.max(min_after_deps);

        for helper in helper_tags_before {
            let sid = working.container.next_root_slot_id();
            let slot = TagSlot::new_parsed(sid, helper.clone());
            working
                .container
                .insert_tag_respecting_clusters(insert_idx, slot);
            insert_idx += 1;
        }
        let sid = working.container.next_root_slot_id();
        let slot = TagSlot::new_parsed(sid, new_tag);
        working
            .container
            .insert_tag_respecting_clusters(insert_idx, slot);
        Ok(())
    }
}

fn sync_scaling_grid(working: &mut MovieSnapshot, char_id: CharacterId, grid: Option<Rect>) {
    // Remove any existing DefineScalingGrid for char_id
    working.container.tags.retain(|slot| {
        if let TagPayload::Parsed(ref t) = slot.payload {
            if let TypedTag::DefineScalingGrid(g) = &**t {
                return g.character_id != char_id;
            }
        }
        true
    });

    match grid {
        Some(splitter) => {
            working.scaling_grids.insert(char_id, splitter);
            let target_pos = working
                .container
                .tags
                .iter()
                .position(|s| s.defined_ids().contains(&char_id))
                .map(|p| p + 1)
                .unwrap_or_else(|| working.container.tags.len().saturating_sub(1));
            let sid = working.container.next_root_slot_id();
            let slot = TagSlot::new_parsed(
                sid,
                TypedTag::DefineScalingGrid(afdec_swf::tag::DefineScalingGridTag {
                    character_id: char_id,
                    splitter,
                }),
            );
            working
                .container
                .insert_tag_respecting_clusters(target_pos, slot);
        }
        None => {
            working.scaling_grids.remove(&char_id);
        }
    }
}

fn reindex_symbol_entries(
    working: &mut MovieSnapshot,
    primary_id: CharacterId,
    primary_kind: SymbolKind,
    helper_ids: &[CharacterId],
) {
    let mut id_to_slot: rustc_hash::FxHashMap<CharacterId, (usize, afdec_core::TagSlotId)> =
        rustc_hash::FxHashMap::default();
    for (idx, slot) in working.container.tags.iter().enumerate() {
        for cid in slot.defined_ids() {
            id_to_slot.insert(cid, (idx, slot.slot_id));
        }
    }
    for (&cid, entry) in &mut working.symbols {
        if let Some(&(idx, sid)) = id_to_slot.get(&cid) {
            entry.tag_index = idx;
            entry.slot_id = sid;
        }
    }
    if let Some(&(idx, sid)) = id_to_slot.get(&primary_id) {
        working.symbols.insert(
            primary_id,
            SymbolEntry {
                kind: primary_kind,
                tag_index: idx,
                slot_id: sid,
            },
        );
    }
    for &hid in helper_ids {
        if let Some(&(idx, sid)) = id_to_slot.get(&hid) {
            working.symbols.insert(
                hid,
                SymbolEntry {
                    kind: SymbolKind::Shape,
                    tag_index: idx,
                    slot_id: sid,
                },
            );
        }
    }
}
