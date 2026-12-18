//! Concrete execution of scene, visual, asset, code, structural patch, and query operations
//! against a mutable CoW [`WorkspaceGraph`] + [`DirtyVerifySet`].

use crate::error::EngineError;
use crate::types::{
    AssetEntryInfo, AssetManageOp, AssetReadOutput, CodeOutlineMember, CodeReadFormat,
    CodeReadOutput, CodeUnitDetailedSummary, CodeUnitOutline, CodeUnitSummary, GraphXrefEdgeView,
    GraphXrefOutput, GraphXrefRequest, MutationOp, MutationStepOutput, SceneSymbolOp, SearchHit,
    SearchScope, SymbolEditTarget, TimelineMutationOp,
};
use crate::verify::DirtyVerifySet;
use afdec_author::build_define_sound_tag;
use afdec_avm1::ast::{As2Item, EventSpec, EventTrigger};
use afdec_avm1::cluster::extract_clusters_from_swf;
use afdec_avm1::{
    button_cond, clip_event, compile_and_write_entry, compute_cluster_entry_metrics,
    decompile_cluster_entry_with_codepage, parse_as2_program_with_codepage, CompileOptions,
};
use afdec_avm2::cfg::build_cfg;
use afdec_avm2::codec::{emit_abc, write_abc_to_swf, AbcEmitOptions};
use afdec_avm2::compile::compile_parsed_method_with_options;
use afdec_avm2::lift::{
    decompile_class, decompile_method, decompile_script, extract_qname_parts,
    inspect_class_outline_fast, inspect_script_outline_fast, list_classes, Avm2UnitOutline,
};
use afdec_avm2::op::decode_instructions;
use afdec_avm2::{
    compile_unit_with_options, parse_method_decl, AbcFileSnapshot, Avm2CompileOptions, MethodKind,
    MethodOwnerKind, TraitData,
};
use afdec_core::{
    AbcId, AfdecUri, As2Target, AssetUriKind, CharacterId, CodeTarget, CodeUri, EntityTarget,
    MovieId, SymbolSelector, SymbolTarget, SymbolUri, TagSlotId,
};
use afdec_graph::{
    index_as3_printed_member_lines, ExternalUrlResolution, MovieSnapshot, SymbolEntry, SymbolKind,
    TimelineLifter, VgFormat, WorkspaceGraph, XrefEdgeKind, XrefExtractContext, XrefNodeId,
    XrefQuery,
};
use afdec_render::{decode_movie_bitmap, encode_rgba8_png};
use afdec_swf::tag::{
    AssetExport, ButtonCondAction, ClipActionRecord, ClipActions, DefineBinaryDataTag,
    DefineBitsLosslessTag, DefineScalingGridTag, DefineSpriteTag, DoAbc2Tag, ExportAssetsTag,
    PlaceObject2Tag, SymbolClassTag, CLIP_EVENT_KEY_PRESS,
};
use afdec_swf::{
    compress_zlib_payload, decompress_zlib_payload, tag_code, PayloadSlice, SwfCodepage, SwfString,
    TagPayload, TagSlot, TypedTag,
};
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::VecDeque;
use std::io::Cursor;
use std::sync::Arc;

/// Executes a single [`MutationOp`] on `ws`, updating `dirty` for downstream `VerifyPipeline`.
pub fn execute_mutation_op(
    ws: &mut WorkspaceGraph,
    dirty: &mut DirtyVerifySet,
    op: &MutationOp,
) -> Result<MutationStepOutput, EngineError> {
    match op {
        MutationOp::SceneMutateTimeline { uri, ops } => {
            exec_scene_mutate_timeline(ws, dirty, uri, ops)
        }
        MutationOp::SceneMutateSymbol(sym_op) => exec_scene_mutate_symbol(ws, dirty, sym_op),
        MutationOp::VisualWriteVg {
            movie_alias,
            target_uri,
            format,
            spec,
            svg,
            planar_weld,
        } => {
            let mid = match target_uri {
                Some(u) => ws.movie_id_by_alias(&u.movie)?,
                None => ws.movie_id_by_alias(movie_alias)?,
            };
            let out = match format {
                VgFormat::AfdecVg => {
                    let s = spec.as_ref().ok_or_else(|| {
                        EngineError::VisualGeometry(
                            "VisualWriteVg with format=afdec_vg requires `spec`".to_owned(),
                        )
                    })?;
                    ws.write_vg(movie_alias, target_uri.as_ref(), s, *planar_weld)?
                }
                VgFormat::Svg => {
                    let xml = svg.as_deref().ok_or_else(|| {
                        EngineError::VisualGeometry(
                            "VisualWriteVg with format=svg requires `svg`".to_owned(),
                        )
                    })?;
                    ws.write_svg(movie_alias, target_uri.as_ref(), xml, *planar_weld)?
                }
            };
            dirty.mark_movie(mid);
            Ok(MutationStepOutput::Visual(out))
        }
        MutationOp::AssetManage(asset_op) => exec_asset_manage(ws, dirty, asset_op),
        MutationOp::CodeWrite {
            uri,
            source,
            expected_hash,
            deobfuscate_cluster,
        } => exec_code_write(
            ws,
            dirty,
            uri,
            source,
            expected_hash.as_deref(),
            *deobfuscate_cluster,
        ),
        MutationOp::CodeStructuralPatch { uri, op } => {
            let mid = ws.movie_id_by_alias(&uri.movie)?;
            let res = ws.apply_structural_patch(uri, op.clone())?;
            if let Some(movie) = ws.movies.get(&mid) {
                for abc in &movie.abcs {
                    dirty.mark_abc_structure(mid, abc.abc_id);
                }
                dirty.mark_all_avm1_in_movie(movie);
            }
            dirty.mark_movie(mid);
            Ok(MutationStepOutput::StructuralPatch {
                uri: res.target_uri,
                created_bridge_name: res.created_bridge_name,
                detail: res.detail,
            })
        }
    }
}

// ============================================================================
// Timeline & Symbol Mutations
// ============================================================================

fn exec_scene_mutate_timeline(
    ws: &mut WorkspaceGraph,
    dirty: &mut DirtyVerifySet,
    uri: &SymbolUri,
    ops: &[TimelineMutationOp],
) -> Result<MutationStepOutput, EngineError> {
    let mid = ws.movie_id_by_alias(&uri.movie)?;

    let updated_tl = ws.mutate_timeline(uri, |tl| {
        for op in ops {
            match op {
                TimelineMutationOp::AddTrack {
                    depth,
                    character_id,
                    instance_name,
                    start_frame,
                    end_frame,
                    clip_depth,
                    initial_keyframe,
                } => {
                    tl.add_track(
                        *depth,
                        *character_id,
                        instance_name.clone(),
                        *start_frame,
                        *end_frame,
                        *clip_depth,
                        initial_keyframe.clone(),
                    )?;
                }
                TimelineMutationOp::ReplaceTrack {
                    depth,
                    replace_frame,
                    end_frame,
                    new_character_id,
                    override_keyframe,
                } => {
                    tl.replace_track(
                        *depth,
                        *replace_frame,
                        *end_frame,
                        *new_character_id,
                        override_keyframe.clone(),
                    )?;
                }
                TimelineMutationOp::RemoveTrack { track_id } => {
                    if !tl.remove_track(*track_id) {
                        return Err(afdec_graph::GraphError::InvalidOperation(format!(
                            "track {} not found in `{uri}`",
                            track_id.0
                        )));
                    }
                }
                TimelineMutationOp::RenameInstance { track_id, new_name } => {
                    tl.rename_instance(*track_id, new_name.clone())?;
                }
                TimelineMutationOp::SetKeyframe { track_id, keyframe } => {
                    tl.set_keyframe(*track_id, keyframe.clone())?;
                }
                TimelineMutationOp::SetClipDepth {
                    track_id,
                    clip_depth,
                } => {
                    tl.set_clip_depth(*track_id, *clip_depth)?;
                }
                TimelineMutationOp::SetFrameCount {
                    frame_count,
                    extend_active_tracks,
                } => {
                    tl.set_frame_count(*frame_count, *extend_active_tracks);
                }
                TimelineMutationOp::ExtendTrack {
                    track_id,
                    new_end_frame,
                } => {
                    tl.extend_track(*track_id, *new_end_frame)?;
                }
                TimelineMutationOp::RemoveKeyframe { track_id, frame } => {
                    tl.remove_keyframe(*track_id, *frame)?;
                }
                TimelineMutationOp::SetTween {
                    track_id,
                    start_frame,
                    end_frame,
                    target_matrix,
                    target_color_transform,
                    easing,
                } => {
                    tl.set_tween(
                        *track_id,
                        *start_frame,
                        *end_frame,
                        *target_matrix,
                        *target_color_transform,
                        *easing,
                    )?;
                }
                TimelineMutationOp::ClearTracks { depth_range } => {
                    tl.clear_tracks(*depth_range);
                }
                TimelineMutationOp::AddFrameLabel {
                    frame,
                    name,
                    is_anchor,
                } => {
                    tl.add_frame_label(*frame, name.clone(), *is_anchor);
                }
                TimelineMutationOp::RemoveFrameLabel { frame, name } => {
                    let before = tl.labels.len();
                    tl.labels
                        .retain(|l| !(l.frame == *frame && l.name == *name));
                    if tl.labels.len() != before {
                        tl.dirty = true;
                    }
                }
            }
        }
        Ok(())
    })?;

    dirty.mark_movie(mid);
    Ok(MutationStepOutput::Timeline {
        uri: uri.clone(),
        frame_count: updated_tl.frame_count,
        track_count: updated_tl.tracks.len(),
    })
}

fn exec_scene_mutate_symbol(
    ws: &mut WorkspaceGraph,
    dirty: &mut DirtyVerifySet,
    op: &SceneSymbolOp,
) -> Result<MutationStepOutput, EngineError> {
    match op {
        SceneSymbolOp::Configure {
            target,
            as3_class,
            export_name,
            scaling_grid_px,
            clear_scaling_grid,
            timeline_ops,
        } => {
            // Resolve against the graph under the transaction lock. A preceding op may
            // allocate any number of helper IDs or change the meaning of an export name.
            let (uri, cid, detail) = match target {
                SymbolEditTarget::NewSprite {
                    movie_alias,
                    frame_count,
                } => {
                    let create = SceneSymbolOp::CreateSprite {
                        movie_alias: movie_alias.clone(),
                        frame_count: *frame_count,
                        export_name: export_name.clone(),
                        as3_class: as3_class.clone(),
                    };
                    let MutationStepOutput::Symbol {
                        uri,
                        character_id,
                        detail,
                    } = exec_scene_mutate_symbol(ws, dirty, &create)?
                    else {
                        unreachable!("CreateSprite returns a symbol")
                    };
                    (uri, character_id, detail)
                }
                SymbolEditTarget::Existing { uri } => {
                    let movie = ws.movie_by_alias(&uri.movie)?;
                    let cid = movie.resolve_symbol_target(&uri.target)?;
                    let stable = if cid.is_stage() {
                        SymbolUri::stage(&movie.alias)
                    } else {
                        SymbolUri::from_id(&movie.alias, cid)
                    };
                    if let Some(class_name) = as3_class {
                        exec_scene_mutate_symbol(
                            ws,
                            dirty,
                            &SceneSymbolOp::BindClass {
                                uri: stable.clone(),
                                class_name: Some(class_name.clone()),
                            },
                        )?;
                    }
                    if let Some(name) = export_name {
                        exec_scene_mutate_symbol(
                            ws,
                            dirty,
                            &SceneSymbolOp::SetExportName {
                                uri: stable.clone(),
                                export_name: Some(name.clone()),
                            },
                        )?;
                    }
                    (stable, cid, format!("updated CharacterId({})", cid.0))
                }
            };
            if *clear_scaling_grid || scaling_grid_px.is_some() {
                exec_scene_mutate_symbol(
                    ws,
                    dirty,
                    &SceneSymbolOp::SetScalingGrid {
                        uri: uri.clone(),
                        splitter_px: if *clear_scaling_grid {
                            None
                        } else {
                            *scaling_grid_px
                        },
                    },
                )?;
            }
            if !timeline_ops.is_empty() {
                exec_scene_mutate_timeline(ws, dirty, &uri, timeline_ops)?;
            }
            Ok(MutationStepOutput::Symbol {
                uri,
                character_id: cid,
                detail,
            })
        }
        SceneSymbolOp::CreateSprite {
            movie_alias,
            frame_count,
            export_name,
            as3_class,
        } => {
            let mid = ws.movie_id_by_alias(movie_alias)?;
            let movie_arc = ws.movies.get(&mid).cloned().ok_or_else(|| EngineError::UriNotFound {
                uri: format!("swf://{movie_alias}"),
                suggestions: Vec::new(),
            })?;
            let mut working = (*movie_arc).clone();
            let cid = working.container.allocator.allocate().ok_or_else(|| {
                EngineError::TopologyInvariantViolation(
                    "CharacterIdAllocator exhausted (65535)".to_owned(),
                )
            })?;
            let fc = (*frame_count).max(1);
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

            let sprite_tag = DefineSpriteTag {
                id: cid,
                frame_count: fc,
                sub_tags,
                sub_tags_dirty: true,
                trailing_bytes: None,
            };
            let first_show = working
                .container
                .tags
                .iter()
                .position(|s| s.code == tag_code::SHOW_FRAME)
                .unwrap_or_else(|| working.container.tags.len().saturating_sub(1));
            let sid = working.container.next_root_slot_id();
            working.container.insert_tag_respecting_clusters(
                first_show,
                TagSlot::new_parsed(sid, TypedTag::DefineSprite(sprite_tag)),
            );

            if let Some(ref cls) = as3_class {
                upsert_symbol_class_binding(&mut working, cid, Some(cls.as_str()));
            }
            if let Some(ref exp) = export_name {
                upsert_export_assets_binding(&mut working, cid, Some(exp.as_str()));
            }

            reindex_all_symbol_slots(&mut working);
            if let Some(sp) = working.container.sprite(cid) {
                let tl = TimelineLifter::lift_sprite(sp, &working.alias);
                Arc::make_mut(&mut working.timelines).insert(cid, tl);
            }
            working.refresh_symbol_hash(cid);
            let alias = working.alias.clone();
            let changed_cls: Vec<String> = as3_class.iter().cloned().collect();
            let changed_exp: Vec<String> = export_name.iter().cloned().collect();
            let updated = Arc::new(working);
            ws.movies.insert(mid, updated);
            ws.sync_after_symbol_configured(mid, cid, &changed_cls, &changed_exp);
            dirty.mark_movie(mid);

            Ok(MutationStepOutput::Symbol {
                uri: SymbolUri::from_id(alias, cid),
                character_id: cid,
                detail: format!("created DefineSprite({}) with {fc} frame(s)", cid.0),
            })
        }
        SceneSymbolOp::DeleteSymbol { uri } => {
            let mid = ws.movie_id_by_alias(&uri.movie)?;
            let movie_arc = ws.movies.get(&mid).cloned().ok_or_else(|| EngineError::UriNotFound {
                uri: uri.to_string(),
                suggestions: Vec::new(),
            })?;
            let cid = movie_arc.resolve_symbol_target(&uri.target)?;
            if cid.is_stage() {
                return Err(EngineError::TopologyInvariantViolation(
                    "cannot delete root Stage symbol".to_owned(),
                ));
            }
            // One ImportAssets tag can define several symbols. Removing that slot
            // would silently drop every other import from the saved movie.
            if movie_arc.imports.contains_key(&cid) {
                return Err(EngineError::TopologyInvariantViolation(format!(
                    "cannot delete imported symbol `{uri}` as a local definition"
                )));
            }
            // Reject deletion if any other tag still references `cid`
            for slot in &movie_arc.container.tags {
                if slot.defined_ids().contains(&cid) {
                    continue;
                }
                if matches!(
                    slot.code,
                    tag_code::SYMBOL_CLASS | tag_code::EXPORT_ASSETS | tag_code::DEFINE_SCALING_GRID
                ) {
                    continue;
                }
                if slot.referenced_ids().contains(&cid)
                    || slot.shape_bitmap_refs().contains(&cid)
                {
                    return Err(EngineError::TopologyInvariantViolation(format!(
                        "cannot delete symbol `{uri}` (CharacterId {}): still referenced by tag code {}",
                        cid.0, slot.code
                    )));
                }
            }

            let old_as3_class = movie_arc.as3_symbol_bindings.get(&cid).cloned();
            let old_exports = movie_arc.as2_exports.get(&cid).cloned().unwrap_or_default();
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
                .any(|u| as2_target_owner(&u.target) == cid);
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
            upsert_symbol_class_binding(&mut working, cid, None);
            upsert_export_assets_binding(&mut working, cid, None);
            remove_scaling_grid_tag(&mut working, cid);
            working.symbols.remove(&cid);
            Arc::make_mut(&mut working.timelines).remove(&cid);
            working.scaling_grids.remove(&cid);
            working.font_names.remove(&cid);
            if working.font_code_tables.contains_key(&cid) {
                Arc::make_mut(&mut working.font_code_tables).remove(&cid);
            }
            working.edit_text_vars.retain(|(id, _, _)| *id != cid);
            working.container.allocator.free(cid);
            reindex_all_symbol_slots(&mut working);
            if has_owned_as2 {
                working
                    .container
                    .cluster_constraints
                    .retain(|c| c.timeline_owner != cid);
                working.avm1_clusters = extract_clusters_from_swf(&mut working.container)?;
                working.refresh_after_avm1_mutation(None);
                dirty.mark_all_avm1_in_movie(&working);
            }
            let removed_uri = AfdecUri::symbol_id(&working.alias, cid);
            Arc::make_mut(&mut working.entity_hashes).remove(&removed_uri);

            let updated = Arc::new(working);
            ws.movies.insert(mid, updated);
            ws.sync_after_symbol_deleted(
                mid,
                cid,
                old_as3_class.as_deref(),
                &old_exports,
                &old_edit_vars,
                has_owned_as2,
                prev_as2_count,
                &prev_cpool,
            );
            dirty.mark_movie(mid);

            Ok(MutationStepOutput::Symbol {
                uri: uri.clone(),
                character_id: cid,
                detail: format!("deleted symbol CharacterId({})", cid.0),
            })
        }
        SceneSymbolOp::BindClass { uri, class_name } => {
            let mid = ws.movie_id_by_alias(&uri.movie)?;
            let movie_arc = ws.movies.get(&mid).cloned().ok_or_else(|| EngineError::UriNotFound {
                uri: uri.to_string(),
                suggestions: Vec::new(),
            })?;
            let cid = movie_arc.resolve_symbol_target(&uri.target)?;
            let old_cls = movie_arc.as3_symbol_bindings.get(&cid).cloned();
            let mut changed_cls = Vec::new();
            if let Some(old) = old_cls {
                changed_cls.push(old);
            }
            if let Some(ref new_c) = class_name {
                if !changed_cls.contains(new_c) {
                    changed_cls.push(new_c.clone());
                }
            }
            let mut working = (*movie_arc).clone();
            upsert_symbol_class_binding(&mut working, cid, class_name.as_deref());
            working.refresh_symbol_hash(cid);
            let updated = Arc::new(working);
            ws.movies.insert(mid, updated);
            ws.sync_after_symbol_configured(mid, cid, &changed_cls, &[]);
            dirty.mark_movie(mid);

            Ok(MutationStepOutput::Symbol {
                uri: uri.clone(),
                character_id: cid,
                detail: match class_name {
                    Some(c) => format!("bound CharacterId({}) -> `{c}`", cid.0),
                    None => format!("unbound SymbolClass for CharacterId({})", cid.0),
                },
            })
        }
        SceneSymbolOp::SetExportName { uri, export_name } => {
            let mid = ws.movie_id_by_alias(&uri.movie)?;
            let movie_arc = ws.movies.get(&mid).cloned().ok_or_else(|| EngineError::UriNotFound {
                uri: uri.to_string(),
                suggestions: Vec::new(),
            })?;
            let cid = movie_arc.resolve_symbol_target(&uri.target)?;
            let mut changed_exps = movie_arc.as2_exports.get(&cid).cloned().unwrap_or_default();
            if let Some(ref new_e) = export_name {
                if !changed_exps.contains(new_e) {
                    changed_exps.push(new_e.clone());
                }
            }
            let mut working = (*movie_arc).clone();
            upsert_export_assets_binding(&mut working, cid, export_name.as_deref());
            working.refresh_symbol_hash(cid);
            let updated = Arc::new(working);
            ws.movies.insert(mid, updated);
            ws.sync_after_symbol_configured(mid, cid, &[], &changed_exps);
            dirty.mark_movie(mid);

            Ok(MutationStepOutput::Symbol {
                uri: uri.clone(),
                character_id: cid,
                detail: match export_name {
                    Some(e) => format!("exported CharacterId({}) as `{e}`", cid.0),
                    None => format!("removed ExportAssets for CharacterId({})", cid.0),
                },
            })
        }
        SceneSymbolOp::SetScalingGrid { uri, splitter_px } => {
            let mid = ws.movie_id_by_alias(&uri.movie)?;
            let movie_arc = ws.movies.get(&mid).cloned().ok_or_else(|| EngineError::UriNotFound {
                uri: uri.to_string(),
                suggestions: Vec::new(),
            })?;
            let cid = movie_arc.resolve_symbol_target(&uri.target)?;
            let mut working = (*movie_arc).clone();
            remove_scaling_grid_tag(&mut working, cid);
            if let Some(px) = splitter_px {
                let rect = px.to_rect_twips();
                working.scaling_grids.insert(cid, rect);
                let pos = working
                    .container
                    .tags
                    .iter()
                    .position(|s| s.defined_ids().contains(&cid))
                    .map(|p| p + 1)
                    .unwrap_or_else(|| working.container.tags.len().saturating_sub(1));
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
            reindex_all_symbol_slots(&mut working);
            working.refresh_symbol_hash(cid);
            ws.movies.insert(mid, Arc::new(working));
            dirty.mark_movie(mid);

            Ok(MutationStepOutput::Symbol {
                uri: uri.clone(),
                character_id: cid,
                detail: "updated DefineScalingGrid".to_owned(),
            })
        }
    }
}

// ============================================================================
// Bitmap & Binary Asset Management (`asset.manage`)
// ============================================================================

fn exec_asset_manage(
    ws: &mut WorkspaceGraph,
    dirty: &mut DirtyVerifySet,
    op: &AssetManageOp,
) -> Result<MutationStepOutput, EngineError> {
    match op {
        AssetManageOp::Remove { uri } => {
            let movie = ws.movie_by_alias(&uri.movie)?;
            let cid = resolve_asset_id(movie, uri)?;
            let op = SceneSymbolOp::DeleteSymbol {
                uri: SymbolUri::from_id(&movie.alias, cid),
            };
            exec_scene_mutate_symbol(ws, dirty, &op)
        }
        AssetManageOp::CreateBitmapRgba {
            movie_alias,
            width,
            height,
            rgba,
        } => {
            let tag = encode_lossless2_from_rgba(CharacterId(0), *width, *height, rgba)?;
            insert_or_replace_asset(
                ws,
                dirty,
                movie_alias,
                None,
                SymbolKind::Bitmap,
                rgba.len(),
                move |cid| {
                    let mut t = tag;
                    t.id = cid;
                    TypedTag::DefineBitsLossless(t)
                },
            )
        }
        AssetManageOp::CreateBitmapPng {
            movie_alias,
            png_bytes,
        } => {
            let (w, h, rgba) = decode_png_to_rgba(png_bytes)?;
            let tag = encode_lossless2_from_rgba(CharacterId(0), w, h, &rgba)?;
            insert_or_replace_asset(
                ws,
                dirty,
                movie_alias,
                None,
                SymbolKind::Bitmap,
                rgba.len(),
                move |cid| {
                    let mut t = tag;
                    t.id = cid;
                    TypedTag::DefineBitsLossless(t)
                },
            )
        }
        AssetManageOp::ReplaceBitmapRgba {
            uri,
            width,
            height,
            rgba,
        } => {
            let tag = encode_lossless2_from_rgba(CharacterId(0), *width, *height, rgba)?;
            insert_or_replace_asset(
                ws,
                dirty,
                &uri.movie,
                Some(uri),
                SymbolKind::Bitmap,
                rgba.len(),
                move |cid| {
                    let mut t = tag;
                    t.id = cid;
                    TypedTag::DefineBitsLossless(t)
                },
            )
        }
        AssetManageOp::ReplaceBitmapPng { uri, png_bytes } => {
            let (w, h, rgba) = decode_png_to_rgba(png_bytes)?;
            let tag = encode_lossless2_from_rgba(CharacterId(0), w, h, &rgba)?;
            insert_or_replace_asset(
                ws,
                dirty,
                &uri.movie,
                Some(uri),
                SymbolKind::Bitmap,
                rgba.len(),
                move |cid| {
                    let mut t = tag;
                    t.id = cid;
                    TypedTag::DefineBitsLossless(t)
                },
            )
        }
        AssetManageOp::CreateBinary { movie_alias, data } => {
            let len = data.len();
            let owned = data.clone();
            insert_or_replace_asset(
                ws,
                dirty,
                movie_alias,
                None,
                SymbolKind::BinaryData,
                len,
                move |cid| {
                    TypedTag::DefineBinaryData(DefineBinaryDataTag {
                        id: cid,
                        reserved: 0,
                        data: PayloadSlice::from_owned(owned),
                    })
                },
            )
        }
        AssetManageOp::ReplaceBinary { uri, data } => {
            let len = data.len();
            let owned = data.clone();
            insert_or_replace_asset(
                ws,
                dirty,
                &uri.movie,
                Some(uri),
                SymbolKind::BinaryData,
                len,
                move |cid| {
                    TypedTag::DefineBinaryData(DefineBinaryDataTag {
                        id: cid,
                        reserved: 0,
                        data: PayloadSlice::from_owned(owned),
                    })
                },
            )
        }
        AssetManageOp::CreateSound {
            movie_alias,
            audio_bytes,
        } => insert_or_replace_sound_asset(ws, dirty, movie_alias, None, audio_bytes),
        AssetManageOp::ReplaceSound { uri, audio_bytes } => {
            insert_or_replace_sound_asset(ws, dirty, &uri.movie, Some(uri), audio_bytes)
        }
    }
}

fn insert_or_replace_sound_asset(
    ws: &mut WorkspaceGraph,
    dirty: &mut DirtyVerifySet,
    movie_alias: &str,
    target_uri: Option<&SymbolUri>,
    audio_bytes: &[u8],
) -> Result<MutationStepOutput, EngineError> {
    let mid = ws.movie_id_by_alias(movie_alias)?;
    let movie_arc = ws
        .movies
        .get(&mid)
        .cloned()
        .ok_or_else(|| EngineError::UriNotFound {
            uri: format!("swf://{movie_alias}"),
            suggestions: Vec::new(),
        })?;
    let mut working = (*movie_arc).clone();
    let (cid, slot_id) = match target_uri {
        Some(u) => {
            let c = working.resolve_symbol_target(&u.target)?;
            let ent = working.symbols.get(&c).copied().ok_or_else(|| {
                EngineError::UriNotFound {
                    uri: u.to_string(),
                    suggestions: Vec::new(),
                }
            })?;
            if ent.kind != SymbolKind::Sound {
                return Err(EngineError::TopologyInvariantViolation(format!(
                    "sound replacement requires an existing Sound at `{u}`"
                )));
            }
            (c, ent.slot_id)
        }
        None => {
            let c = working.container.allocator.allocate().ok_or_else(|| {
                EngineError::TopologyInvariantViolation(
                    "CharacterIdAllocator exhausted (65535)".to_owned(),
                )
            })?;
            (c, working.container.next_root_slot_id())
        }
    };

    let (sound_slot, _sound_meta) = build_define_sound_tag(slot_id, cid, audio_bytes)?;
    let body_len = match &sound_slot.payload {
        TagPayload::Opaque { owned, span, .. } => {
            owned.as_deref().map_or(span.len() as usize, |v| v.len())
        }
        TagPayload::Parsed(_) => audio_bytes.len(),
    };

    if target_uri.is_some() {
        let slot = working
            .container
            .tags
            .iter_mut()
            .find(|s| s.slot_id == slot_id)
            .ok_or_else(|| {
                EngineError::TopologyInvariantViolation(format!(
                    "missing definition slot for sound {cid}"
                ))
            })?;
        *slot = sound_slot;
    } else {
        let first_show = working
            .container
            .tags
            .iter()
            .position(|s| s.code == tag_code::SHOW_FRAME)
            .unwrap_or_else(|| working.container.tags.len().saturating_sub(1));
        working
            .container
            .insert_tag_respecting_clusters(first_show, sound_slot);
    }

    reindex_all_symbol_slots(&mut working);
    if let Some(pos) = working
        .container
        .tags
        .iter()
        .position(|s| s.defined_ids().contains(&cid))
    {
        working.symbols.insert(
            cid,
            SymbolEntry {
                kind: SymbolKind::Sound,
                tag_index: pos,
                slot_id: working.container.tags[pos].slot_id,
            },
        );
    }
    working.refresh_symbol_hash(cid);
    let alias = working.alias.clone();
    ws.movies.insert(mid, Arc::new(working));
    dirty.mark_movie(mid);

    Ok(MutationStepOutput::Asset {
        uri: SymbolUri::from_id(alias, cid),
        character_id: cid,
        byte_len: body_len,
    })
}

fn insert_or_replace_asset<F>(
    ws: &mut WorkspaceGraph,
    dirty: &mut DirtyVerifySet,
    movie_alias: &str,
    target_uri: Option<&SymbolUri>,
    kind: SymbolKind,
    byte_len: usize,
    build_tag: F,
) -> Result<MutationStepOutput, EngineError>
where
    F: FnOnce(CharacterId) -> TypedTag,
{
    let mid = ws.movie_id_by_alias(movie_alias)?;
    let movie_arc = ws.movies.get(&mid).cloned().ok_or_else(|| EngineError::UriNotFound {
        uri: format!("swf://{movie_alias}"),
        suggestions: Vec::new(),
    })?;
    let mut working = (*movie_arc).clone();
    let cid = match target_uri {
        Some(u) => {
            let c = working.resolve_symbol_target(&u.target)?;
            if working.symbols.get(&c).map(|s| s.kind) != Some(kind) {
                return Err(EngineError::TopologyInvariantViolation(format!(
                    "asset replacement requires an existing {kind:?} at `{u}`"
                )));
            }
            c
        }
        None => working.container.allocator.allocate().ok_or_else(|| {
            EngineError::TopologyInvariantViolation(
                "CharacterIdAllocator exhausted (65535)".to_owned(),
            )
        })?,
    };
    let tag = build_tag(cid);
    if let Some(ent) = working.symbols.get(&cid).copied() {
        let slot = working
            .container
            .tags
            .iter_mut()
            .find(|s| s.slot_id == ent.slot_id)
            .ok_or_else(|| EngineError::TopologyInvariantViolation(format!(
                "missing definition for asset {cid}"
            )))?;
        slot.set_parsed(tag);
    } else {
        let first_show = working
            .container
            .tags
            .iter()
            .position(|s| s.code == tag_code::SHOW_FRAME)
            .unwrap_or_else(|| working.container.tags.len().saturating_sub(1));
        let sid = working.container.next_root_slot_id();
        working
            .container
            .insert_tag_respecting_clusters(first_show, TagSlot::new_parsed(sid, tag));
    }
    reindex_all_symbol_slots(&mut working);
    if let Some(pos) = working
        .container
        .tags
        .iter()
        .position(|s| s.defined_ids().contains(&cid))
    {
        working.symbols.insert(
            cid,
            SymbolEntry {
                kind,
                tag_index: pos,
                slot_id: working.container.tags[pos].slot_id,
            },
        );
    }
    working.refresh_symbol_hash(cid);
    let alias = working.alias.clone();
    ws.movies.insert(mid, Arc::new(working));
    dirty.mark_movie(mid);

    Ok(MutationStepOutput::Asset {
        uri: SymbolUri::from_id(alias, cid),
        character_id: cid,
        byte_len,
    })
}

fn decode_png_to_rgba(png_bytes: &[u8]) -> Result<(u16, u16, Vec<u8>), EngineError> {
    let mut decoder = png::Decoder::new(Cursor::new(png_bytes));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder
        .read_info()
        .map_err(|e| EngineError::VisualGeometry(format!("invalid PNG image: {e}")))?;
    let mut buf = vec![0u8; reader.output_buffer_size().unwrap_or(0)];
    let info = reader
        .next_frame(&mut buf)
        .map_err(|e| EngineError::VisualGeometry(format!("failed to decode PNG frame: {e}")))?;
    let w = u16::try_from(info.width)
        .map_err(|_| EngineError::VisualGeometry("PNG width exceeds u16::MAX".to_owned()))?;
    let h = u16::try_from(info.height)
        .map_err(|_| EngineError::VisualGeometry("PNG height exceeds u16::MAX".to_owned()))?;
    let raw = &buf[..info.buffer_size()];
    let rgba = match info.color_type {
        png::ColorType::Rgba => raw.to_vec(),
        png::ColorType::Rgb => {
            let mut out = Vec::with_capacity((w as usize) * (h as usize) * 4);
            for px in raw.chunks_exact(3) {
                out.extend_from_slice(&[px[0], px[1], px[2], 255]);
            }
            out
        }
        png::ColorType::GrayscaleAlpha => {
            let mut out = Vec::with_capacity((w as usize) * (h as usize) * 4);
            for px in raw.chunks_exact(2) {
                out.extend_from_slice(&[px[0], px[0], px[0], px[1]]);
            }
            out
        }
        png::ColorType::Grayscale => {
            let mut out = Vec::with_capacity((w as usize) * (h as usize) * 4);
            for &g in raw {
                out.extend_from_slice(&[g, g, g, 255]);
            }
            out
        }
        other => {
            return Err(EngineError::VisualGeometry(format!(
                "unsupported PNG color type: {other:?}"
            )));
        }
    };
    Ok((w, h, rgba))
}

fn encode_lossless2_from_rgba(
    id: CharacterId,
    width: u16,
    height: u16,
    rgba: &[u8],
) -> Result<DefineBitsLosslessTag, EngineError> {
    let expected = (width as usize) * (height as usize) * 4;
    if width == 0 || height == 0 || rgba.len() != expected {
        return Err(EngineError::VisualGeometry(format!(
            "RGBA buffer length mismatch: expected {expected} bytes for {width}x{height}, got {}",
            rgba.len()
        )));
    }
    // SWF DefineBitsLossless2 format 5 = 32-bit premultiplied ARGB
    let mut argb = Vec::with_capacity(expected);
    for px in rgba.chunks_exact(4) {
        let a = u16::from(px[3]);
        let r = ((u16::from(px[0]) * a + 127) / 255) as u8;
        let g = ((u16::from(px[1]) * a + 127) / 255) as u8;
        let b = ((u16::from(px[2]) * a + 127) / 255) as u8;
        argb.extend_from_slice(&[px[3], r, g, b]);
    }
    let zlib_data = compress_zlib_payload(&argb, 6)?;
    Ok(DefineBitsLosslessTag {
        has_alpha: true,
        id,
        bitmap_format: 5,
        width,
        height,
        bitmap_color_table_size: None,
        zlib_bitmap_data: PayloadSlice::from_owned(zlib_data),
    })
}

// ============================================================================
// Dual-VM Code Writing (`code.write` with `expected_hash` optimistic lock)
// ============================================================================

// A redundant @ns suffix on a unique member is a valid selector, but only
// the canonical spelling is indexed. Never treat an ambiguous name as hash "".
fn fingerprint_uri(movie: &MovieSnapshot, uri: &CodeUri) -> Result<AfdecUri, EngineError> {
    let key = AfdecUri::from(uri.clone());
    let CodeTarget::As3 {
        class_name,
        member: Some(anchor),
    } = &uri.target
    else {
        return Ok(key);
    };
    if movie.entity_hashes.contains_key(&key) {
        return Ok(key);
    }
    let (name, ns) = MovieSnapshot::parse_member_anchor(anchor);
    if ns.is_some() {
        if movie.resolve_as3_method(class_name, Some(anchor)).is_some() {
            return Ok(AfdecUri::as3(&uri.movie, class_name, Some(name.to_owned())));
        }
    } else if movie.resolve_as3_method(class_name, Some(anchor)).is_some() {
        let prefix = format!("{uri}@ns");
        let mut candidates: Vec<_> = movie
            .entity_hashes
            .keys()
            .filter_map(|u| match &u.entity {
                EntityTarget::As3 {
                    class_name: cls,
                    member: Some(_),
                } if cls == class_name => Some(u.to_string()),
                _ => None,
            })
            .filter(|s| s.starts_with(&prefix))
            .collect();
        candidates.sort();
        return Err(EngineError::AmbiguousUri {
            uri: uri.to_string(),
            candidates,
        });
    }
    Ok(key)
}

fn target_mismatch(uri: &CodeUri, message: String) -> EngineError {
    EngineError::SymbolResolution {
        line: 1,
        column: 1,
        span: None,
        symbol: uri.to_string(),
        candidate_namespaces: Vec::new(),
        message,
    }
}

// The compiler edits a method slot by index. Match the declaration to the actual
// trait first, including getter/setter pairs and explicitly anchored namespaces.
fn check_method_target(
    abc: &AbcFileSnapshot,
    method_idx: u32,
    decl: &afdec_avm2::MethodDecl,
    uri: &CodeUri,
) -> Result<(), EngineError> {
    let sem = abc.semantic_index();
    let matches = match sem.method_owner(method_idx) {
        MethodOwnerKind::InstanceCtor { class_idx } => {
            decl.name.raw == sem.structure.class_layouts[*class_idx].class_name
                && matches!(decl.kind, MethodKind::Normal | MethodKind::Constructor)
                && !decl.is_static
        }
        MethodOwnerKind::ClassCinit { .. } => {
            decl.name.as_str() == "cinit" && decl.kind == MethodKind::Normal
        }
        MethodOwnerKind::InstanceTrait {
            class_idx,
            trait_idx,
            method_kind,
            ..
        }
        | MethodOwnerKind::ClassTrait {
            class_idx,
            trait_idx,
            method_kind,
            ..
        } => {
            let is_static = matches!(
                sem.method_owner(method_idx),
                MethodOwnerKind::ClassTrait { .. }
            );
            let tr = if is_static {
                &abc.classes[*class_idx].traits[*trait_idx]
            } else {
                &abc.instances[*class_idx].traits[*trait_idx]
            };
            let (_, name, ns) = afdec_avm2::lift::extract_qname_parts(abc, tr.name);
            name == decl.name.raw
                && *method_kind == decl.kind
                && (!decl.is_static || is_static)
                && decl.ns_anchor.map_or(true, |id| id == ns)
        }
        _ => false,
    };
    if !matches {
        return Err(target_mismatch(
            uri,
            format!(
                "method declaration `{}` does not match the selected member `{uri}`",
                decl.name.as_str()
            ),
        ));
    }
    Ok(())
}

fn exec_code_write(
    ws: &mut WorkspaceGraph,
    dirty: &mut DirtyVerifySet,
    uri: &CodeUri,
    source: &str,
    expected_hash: Option<&str>,
    deobfuscate_cluster: bool,
) -> Result<MutationStepOutput, EngineError> {
    let mid = ws.movie_id_by_alias(&uri.movie)?;
    let movie_arc = ws.movies.get(&mid).cloned().ok_or_else(|| EngineError::UriNotFound {
        uri: uri.to_string(),
        suggestions: Vec::new(),
    })?;

    // Optimistic concurrency lock check (`-32004 OptimisticLockMismatch`)
    let afdec_uri = fingerprint_uri(&movie_arc, uri)?;
    if let Some(exp) = expected_hash {
        let actual = movie_arc
            .entity_hashes
            .get(&afdec_uri)
            .map(|fp| fp.content_hash.as_str())
            .unwrap_or("");
        if actual != exp {
            return Err(EngineError::OptimisticLockMismatch {
                uri: uri.to_string(),
                expected_hash: exp.to_owned(),
                actual_hash: actual.to_owned(),
            });
        }
    }

    match &uri.target {
        CodeTarget::As3 { class_name, member } => {
            let mut working = (*movie_arc).clone();
            let strict_opts = Avm2CompileOptions {
                strict_domain: true,
            };

            // Surgical single-method edit when `#member` anchor is specified
            if let Some(anchor) = member.as_deref() {
                let (abc_idx, cidx, method_idx) = working
                    .resolve_as3_method(class_name, Some(anchor))
                    .ok_or_else(|| EngineError::UriNotFound {
                        uri: uri.to_string(),
                        suggestions: suggest_as3_member_uris(&working, class_name, anchor),
                    })?;
                let prev_len = working.abcs[abc_idx]
                    .body_for_method(method_idx)
                    .map(|(_, b)| b.code_bytes(&working.abcs[abc_idx].backing_bytes).len() as i64)
                    .unwrap_or(0);
                let decl = parse_method_decl(source)?;
                check_method_target(&working.abcs[abc_idx], method_idx, &decl, uri)?;
                let res = compile_parsed_method_with_options(
                    &mut working.abcs[abc_idx],
                    method_idx,
                    decl,
                    Some(ws.app_domains.as_ref()),
                    &working.alias,
                    strict_opts,
                )?;
                let delta = res.compiled_code_len as i64 - prev_len;
                let abc_id = working.abcs[abc_idx].abc_id;
                let sig_changed = res.signature_changed;
                write_abc_to_swf(
                    &mut working.container,
                    &working.abcs[abc_idx],
                    &AbcEmitOptions::default(),
                )?;
                if sig_changed {
                    working.refresh_abc_classes_hashes(
                        abc_idx,
                        &[cidx],
                        movie_arc.abcs.get(abc_idx),
                    );
                } else {
                    working.refresh_as3_method_hash(abc_idx, cidx, res.method_idx);
                }
                let new_hash = working
                    .entity_hashes
                    .get(&afdec_uri)
                    .map(|fp| fp.content_hash.clone());
                let updated = Arc::new(working);
                ws.movies.insert(mid, updated);
                if sig_changed {
                    dirty.mark_abc_structure(mid, abc_id);
                } else {
                    dirty.mark_as3_method(mid, abc_id, res.method_idx);
                }
                ws.sync_after_as3_method_edit(mid, abc_idx, cidx, res.method_idx, sig_changed);
                return Ok(MutationStepOutput::Code {
                    uri: uri.clone(),
                    content_hash: new_hash,
                    compiled_bytes_delta: delta,
                    detail: format!(
                        "compiled AS3 method `{class_name}#{anchor}` ({} bytes)",
                        res.compiled_code_len
                    ),
                });
            }

            // Whole-class / compilation-unit / standalone-script edit or creation
            let script_target = if working.find_as3_class(class_name).is_none() {
                working.find_as3_script(class_name)
            } else {
                None
            };
            let abc_idx = if let Some((ai, _)) = working.find_as3_class(class_name) {
                ai
            } else if let Some((ai, _)) = script_target {
                ai
            } else if !working.abcs.is_empty() {
                let first_show_idx = working
                    .container
                    .tags
                    .iter()
                    .position(|s| s.code == tag_code::SHOW_FRAME)
                    .unwrap_or(working.container.tags.len());
                let frame1_abc = working
                    .abcs
                    .iter()
                    .enumerate()
                    .rev()
                    .find_map(|(ai, abc)| {
                        working
                            .container
                            .tags
                            .iter()
                            .position(|s| s.slot_id == abc.tag_slot)
                            .filter(|&pos| pos < first_show_idx)
                            .map(|_| ai)
                    })
                    .unwrap_or(0);
                let mut min_dep_abc = 0usize;
                if working.abcs.len() > 1 {
                    for (ai, abc) in working.abcs.iter().enumerate().skip(frame1_abc + 1) {
                        let sem = abc.semantic_index();
                        let refs_later = sem.structure.class_layouts.iter().any(|cl| {
                            let short = cl.qname.rsplit('.').next().unwrap_or(cl.qname.as_str());
                            !short.is_empty() && source.contains(short)
                        });
                        if refs_later {
                            min_dep_abc = ai;
                        }
                    }
                }
                frame1_abc.max(min_dep_abc)
            } else {
                // Ensure SWF version >= 9 and FileAttributes(69) at tag index 0 has action_script_3 = true
                // so Flash Player 32 boots AVM2 and executes the synthesized DoABC2 tag.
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

                // Create a brand-new DoABC2 tag if the movie had no ABCs yet (always preceding
                // any existing SymbolClass or ShowFrame tag so SymbolClass sees defined ABC classes!)
                let slot_id = working.container.next_root_slot_id();
                let new_abc = AbcFileSnapshot::new_empty(AbcId(0), slot_id, "frame1");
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

            let prev_abc_len: i64 = working.abcs[abc_idx]
                .bodies
                .iter()
                .map(|b| b.code_bytes(&working.abcs[abc_idx].backing_bytes).len() as i64)
                .sum();
            let res = compile_unit_with_options(
                &mut working.abcs[abc_idx],
                source,
                Some(ws.app_domains.as_ref()),
                &working.alias,
                strict_opts,
            )?;
            let abc = &working.abcs[abc_idx];
            let sem = abc.semantic_index();
            if script_target.is_some() {
                // Standalone script edit (`__script_<abc>_<sidx>`): must not overwrite any pre-existing class
                if res.class_indices.iter().any(|&idx| {
                    movie_arc
                        .find_as3_class(&sem.structure.class_layouts[idx].qname)
                        .is_some()
                }) {
                    return Err(target_mismatch(
                        uri,
                        format!(
                            "script unit `{class_name}` cannot overwrite an existing class in `{}`",
                            working.alias
                        ),
                    ));
                }
            } else {
                // An optimistic lock on A must never authorize modifying an existing B.
                // Permit new companion classes in a compilation unit containing A.
                let target_idx = sem.find_class_by_qname(class_name);
                if !target_idx.is_some_and(|idx| res.class_indices.contains(&idx))
                    || res.class_indices.iter().any(|&idx| {
                        Some(idx) != target_idx
                            && movie_arc
                                .find_as3_class(&sem.structure.class_layouts[idx].qname)
                                .is_some()
                    })
                {
                    let names: Vec<_> = res
                        .class_indices
                        .iter()
                        .map(|&i| sem.structure.class_layouts[i].qname.as_str())
                        .collect();
                    return Err(target_mismatch(
                        uri,
                        format!(
                            "unit must declare `{class_name}` and leave other existing classes unchanged. Compiled {names:?}"
                        ),
                    ));
                }
            }
            let new_abc_len: i64 = working.abcs[abc_idx]
                .bodies
                .iter()
                .map(|b| b.code_bytes(&working.abcs[abc_idx].backing_bytes).len() as i64)
                .sum();
            let abc_id = working.abcs[abc_idx].abc_id;
            write_abc_to_swf(
                &mut working.container,
                &working.abcs[abc_idx],
                &AbcEmitOptions::default(),
            )?;
            let prev_abc_opt = movie_arc.abcs.get(abc_idx);
            if script_target.is_some() {
                working.refresh_abc_hashes(abc_idx);
            } else {
                working.refresh_abc_classes_hashes(abc_idx, &res.class_indices, prev_abc_opt);
            }
            let new_hash = working
                .entity_hashes
                .get(&afdec_uri)
                .map(|fp| fp.content_hash.clone());
            let updated = Arc::new(working);
            ws.movies.insert(mid, updated);
            ws.sync_after_as3_class_or_abc_edit(
                mid,
                abc_idx,
                &res.class_indices,
                &[],
                prev_abc_opt,
            );
            dirty.mark_abc_structure(mid, abc_id);

            Ok(MutationStepOutput::Code {
                uri: uri.clone(),
                content_hash: new_hash,
                compiled_bytes_delta: new_abc_len - prev_abc_len,
                detail: format!(
                    "compiled AS3 unit `{class_name}` (recompiled={}, preserved={}, added_methods={}, added_fields={})",
                    res.recompiled_methods,
                    res.preserved_methods,
                    res.added_methods,
                    res.added_fields
                ),
            })
        }
        CodeTarget::As2(as2_target) => {
            let mut working = (*movie_arc).clone();
            let swf_ver = working.container.header.version;
            let opts = CompileOptions {
                swf_version: swf_ver,
                use_constant_pool: swf_ver >= 5,
                deobfuscate: deobfuscate_cluster,
            };

            let prev_cpool = WorkspaceGraph::movie_fallback_cpool(&movie_arc);
            let prev_as2_count = movie_arc.as2_units.len();

            if let Some(&uid) = working.as2_target_to_unit.get(as2_target) {
                let cl_idx = working.as2_units[uid.0 as usize].cluster_idx;
                let prev_len = working.avm1_clusters[cl_idx].total_len as i64;
                let compiled = compile_and_write_entry(
                    &mut working.container,
                    &mut working.avm1_clusters[cl_idx],
                    as2_target,
                    source,
                    opts,
                    &working.alias,
                )?;
                let new_len = working.avm1_clusters[cl_idx].total_len as i64;
                let owner = as2_target_owner(as2_target);
                working.refresh_after_avm1_mutation(Some(owner));
                let new_hash = working
                    .entity_hashes
                    .get(&afdec_uri)
                    .map(|fp| fp.content_hash.clone());
                let updated = Arc::new(working);
                ws.movies.insert(mid, updated);
                ws.sync_after_avm1_edit(
                    mid,
                    Some(as2_target),
                    &prev_cpool,
                    false,
                    prev_as2_count,
                    Some(owner),
                );
                dirty.mark_avm1_cluster(mid, cl_idx);

                Ok(MutationStepOutput::Code {
                    uri: uri.clone(),
                    content_hash: new_hash,
                    compiled_bytes_delta: new_len - prev_len,
                    detail: format!("compiled AS2 entry ({} bytes)", compiled.bytes.len()),
                })
            } else {
                // Create a brand-new AVM1 handler (frame script, init action, or button condition)
                let compiled_len = synthesize_new_as2_target(
                    &mut working,
                    as2_target,
                    source,
                    opts,
                    &afdec_uri,
                )?;
                working.avm1_clusters = extract_clusters_from_swf(&mut working.container)?;
                let owner = as2_target_owner(as2_target);
                working.refresh_after_avm1_mutation(Some(owner));
                let new_hash = working
                    .entity_hashes
                    .get(&afdec_uri)
                    .map(|fp| fp.content_hash.clone());
                dirty.mark_all_avm1_in_movie(&working);
                let updated = Arc::new(working);
                ws.movies.insert(mid, updated);
                ws.sync_after_avm1_edit(
                    mid,
                    Some(as2_target),
                    &prev_cpool,
                    true,
                    prev_as2_count,
                    Some(owner),
                );

                Ok(MutationStepOutput::Code {
                    uri: uri.clone(),
                    content_hash: new_hash,
                    compiled_bytes_delta: compiled_len as i64,
                    detail: format!("created AS2 handler ({compiled_len} bytes)"),
                })
            }
        }
    }
}

fn synthesize_new_as2_target(
    working: &mut MovieSnapshot,
    target: &As2Target,
    source: &str,
    opts: CompileOptions,
    uri: &AfdecUri,
) -> Result<usize, EngineError> {
    let eff_cp = if opts.swf_version <= 5 {
        working.legacy_codepage
    } else {
        SwfCodepage::Utf8
    };
    let program = parse_as2_program_with_codepage(source, eff_cp)?;
    let compiled = afdec_avm1::compile_as2_program(&program, opts, uri)?;
    let byte_len = compiled.bytes.len();
    let payload = PayloadSlice::from_owned(compiled.bytes);

    match target {
        As2Target::RootFrameAction { frame, .. } => {
            let insert_pos = find_frame_insert_pos(&working.container.tags, *frame)?;
            let sid = working.container.next_root_slot_id();
            working.container.insert_tag_respecting_clusters(
                insert_pos,
                TagSlot::new_parsed(sid, TypedTag::DoAction(payload)),
            );
            reindex_all_symbol_slots(working);
            Ok(byte_len)
        }
        As2Target::SymbolFrameAction { symbol, frame, .. } => {
            if working.container.sprite(*symbol).is_none() {
                return Err(EngineError::UriNotFound {
                    uri: uri.to_string(),
                    suggestions: suggest_as2_unit_uris(working, target),
                });
            }
            let sprite = working.container.sprite_mut(*symbol).unwrap();
            let mut insert_pos = find_frame_insert_pos(&sprite.sub_tags, *frame)?;
            if insert_pos > 0 && insert_pos < sprite.sub_tags.len() {
                if let (Some(prev_c), Some(curr_c)) = (
                    sprite.sub_tags[insert_pos - 1].cluster_id,
                    sprite.sub_tags[insert_pos].cluster_id,
                ) {
                    if prev_c == curr_c {
                        while insert_pos > 0
                            && sprite.sub_tags[insert_pos - 1].cluster_id == Some(curr_c)
                        {
                            insert_pos -= 1;
                        }
                    }
                }
            }
            let next_id = sprite
                .sub_tags
                .iter()
                .map(|t| t.slot_id.0)
                .max()
                .unwrap_or(0)
                + 1;
            sprite.sub_tags.insert(
                insert_pos,
                TagSlot::new_parsed(TagSlotId(next_id), TypedTag::DoAction(payload)),
            );
            sprite.sub_tags_dirty = true;
            Ok(byte_len)
        }
        As2Target::SymbolInit { symbol } => {
            let pos = working
                .container
                .tags
                .iter()
                .position(|s| s.defined_ids().contains(symbol))
                .map(|p| p + 1)
                .ok_or_else(|| EngineError::UriNotFound {
                    uri: uri.to_string(),
                    suggestions: suggest_as2_unit_uris(working, target),
                })?;
            let sid = working.container.next_root_slot_id();
            working.container.insert_tag_respecting_clusters(
                pos,
                TagSlot::new_parsed(
                    sid,
                    TypedTag::DoInitAction(afdec_swf::tag::DoInitActionTag {
                        sprite_id: *symbol,
                        actions: payload,
                    }),
                ),
            );
            reindex_all_symbol_slots(working);
            Ok(byte_len)
        }
        As2Target::ButtonCond { button, cond_index } => {
            let cond_mask =
                extract_button_cond_mask(&program).unwrap_or(button_cond::OVER_DOWN_TO_OVER_UP);
            let slot_idx = working
                .symbols
                .get(button)
                .map(|e| e.tag_index)
                .ok_or_else(|| EngineError::UriNotFound {
                    uri: uri.to_string(),
                    suggestions: suggest_as2_unit_uris(working, target),
                })?;
            let slot = &mut working.container.tags[slot_idx];
            match &mut slot.payload {
                TagPayload::Parsed(typed) => match Arc::make_mut(typed) {
                    TypedTag::DefineButton2(b) => {
                        let idx = *cond_index as usize;
                        if idx < b.actions.len() {
                            b.actions[idx] = ButtonCondAction {
                                conditions: cond_mask,
                                action_bytes: payload,
                            };
                        } else {
                            b.actions.push(ButtonCondAction {
                                conditions: cond_mask,
                                action_bytes: payload,
                            });
                        }
                        slot.dirty = true;
                        Ok(byte_len)
                    }
                    _ => Err(EngineError::TopologyInvariantViolation(format!(
                        "CharacterId({}) is not a DefineButton2",
                        button.0
                    ))),
                },
                TagPayload::Opaque { .. } => Err(EngineError::TopologyInvariantViolation(format!(
                    "CharacterId({}) is opaque",
                    button.0
                ))),
            }
        }
        As2Target::RootClipEvent { depth, event } => {
            let (ev_flags, key_code) = extract_clip_event_mask(&program, event);
            attach_clip_action_at_depth(
                &mut working.container.tags,
                *depth,
                ev_flags,
                key_code,
                payload,
                uri,
            )?;
            Ok(byte_len)
        }
        As2Target::SymbolClipEvent {
            symbol,
            depth,
            event,
        } => {
            let (ev_flags, key_code) = extract_clip_event_mask(&program, event);
            if working.container.sprite(*symbol).is_none() {
                return Err(EngineError::UriNotFound {
                    uri: uri.to_string(),
                    suggestions: suggest_as2_unit_uris(working, target),
                });
            }
            let sprite = working.container.sprite_mut(*symbol).unwrap();
            attach_clip_action_at_depth(
                &mut sprite.sub_tags,
                *depth,
                ev_flags,
                key_code,
                payload,
                uri,
            )?;
            sprite.sub_tags_dirty = true;
            Ok(byte_len)
        }
    }
}

fn attach_clip_action_at_depth(
    tags: &mut [TagSlot],
    target_depth: u16,
    event_flags: u32,
    key_code: Option<u8>,
    payload: PayloadSlice,
    uri: &AfdecUri,
) -> Result<(), EngineError> {
    let mut found_slot: Option<usize> = None;
    for (idx, slot) in tags.iter().enumerate() {
        if let TagPayload::Parsed(ref typed) = slot.payload {
            let d_opt = match &**typed {
                TypedTag::PlaceObject(p) => Some(p.depth),
                TypedTag::PlaceObject2(p) => Some(p.depth),
                TypedTag::PlaceObject3(p) => Some(p.depth),
                TypedTag::PlaceObject4(p) => Some(p.base.depth),
                _ => None,
            };
            if d_opt == Some(target_depth) {
                found_slot = Some(idx);
                break;
            }
        }
    }
    let Some(slot_idx) = found_slot else {
        return Err(EngineError::UriNotFound {
            uri: uri.to_string(),
            suggestions: Vec::new(),
        });
    };

    let rec = ClipActionRecord {
        event_flags,
        key_code,
        action_bytes: payload,
    };
    let upsert_into = |clip_actions: &mut Option<ClipActions>| {
        let ca = clip_actions.get_or_insert_with(|| ClipActions {
            reserved: 0,
            all_event_flags: 0,
            records: Vec::new(),
        });
        if let Some(existing) = ca
            .records
            .iter_mut()
            .find(|r| r.event_flags == event_flags && r.key_code == key_code)
        {
            *existing = rec;
        } else {
            ca.records.push(rec);
        }
        ca.all_event_flags = ca.records.iter().fold(0u32, |acc, r| acc | r.event_flags);
    };

    let slot = &mut tags[slot_idx];
    if let TagPayload::Parsed(ref mut typed) = slot.payload {
        match Arc::make_mut(typed) {
            TypedTag::PlaceObject(p1) => {
                let mut ca = Some(ClipActions {
                    reserved: 0,
                    all_event_flags: 0,
                    records: Vec::new(),
                });
                upsert_into(&mut ca);
                let p2 = PlaceObject2Tag {
                    is_move: false,
                    depth: p1.depth,
                    character_id: Some(p1.character_id),
                    matrix: Some(p1.matrix),
                    color_transform: p1.color_transform,
                    ratio: None,
                    name: None,
                    clip_depth: None,
                    clip_actions: ca,
                };
                slot.set_parsed(TypedTag::PlaceObject2(p2));
            }
            TypedTag::PlaceObject2(p2) => {
                upsert_into(&mut p2.clip_actions);
                slot.dirty = true;
            }
            TypedTag::PlaceObject3(p3) => {
                upsert_into(&mut p3.clip_actions);
                slot.dirty = true;
            }
            TypedTag::PlaceObject4(p4) => {
                upsert_into(&mut p4.base.clip_actions);
                slot.dirty = true;
            }
            _ => unreachable!(),
        }
    }
    Ok(())
}

fn extract_clip_event_mask(program: &afdec_avm1::As2Program, fallback_event: &str) -> (u32, Option<u8>) {
    if program.items.len() == 1 {
        if let As2Item::EventHandler(ev) = &program.items[0] {
            if let EventTrigger::ClipEvent(specs) = &ev.trigger {
                let mut mask = 0u32;
                let mut key_code = None;
                for spec in specs {
                    match spec {
                        EventSpec::Named(name) => {
                            for &(bit, label) in clip_event::ALL_NAMED {
                                if label.eq_ignore_ascii_case(name) {
                                    mask |= bit;
                                }
                            }
                        }
                        EventSpec::KeyPress(code) => {
                            mask |= CLIP_EVENT_KEY_PRESS;
                            key_code = Some(*code);
                        }
                    }
                }
                if mask != 0 {
                    return (mask, key_code);
                }
            }
        }
    }
    let mut fallback_mask = 0u32;
    for part in fallback_event.split(['+', '|', ',']) {
        let trimmed = part.trim();
        for &(bit, label) in clip_event::ALL_NAMED {
            if label.eq_ignore_ascii_case(trimmed) {
                fallback_mask |= bit;
            }
        }
    }
    if fallback_mask != 0 {
        (fallback_mask, None)
    } else {
        (clip_event::LOAD, None)
    }
}

fn extract_button_cond_mask(program: &afdec_avm1::As2Program) -> Option<u16> {
    if program.items.len() != 1 {
        return None;
    }
    let As2Item::EventHandler(ev) = &program.items[0] else {
        return None;
    };
    let EventTrigger::ButtonCond(specs) = &ev.trigger else {
        return None;
    };
    let mut mask = 0u16;
    for spec in specs {
        match spec {
            EventSpec::Named(name) => {
                for &(bit, label) in button_cond::ALL_NAMED {
                    if label.eq_ignore_ascii_case(name) {
                        mask |= bit;
                    }
                }
            }
            EventSpec::KeyPress(code) => {
                mask |= (u16::from(*code) & 0x7F) << 9;
            }
        }
    }
    (mask != 0).then_some(mask)
}

fn find_frame_insert_pos(tags: &[TagSlot], target_frame: u16) -> Result<usize, EngineError> {
    let want = target_frame.max(1);
    let mut current_frame = 1u16;
    for (idx, slot) in tags.iter().enumerate() {
        if slot.code == tag_code::SHOW_FRAME {
            if current_frame == want {
                return Ok(idx);
            }
            current_frame = current_frame.saturating_add(1);
        }
    }
    Err(EngineError::TopologyInvariantViolation(format!(
        "frame {want} out of range (timeline has {} frame(s))",
        current_frame.saturating_sub(1)
    )))
}

// ============================================================================
// Read & Query Helpers (`code.list_units`, `code.read`, `graph.search`, `graph.xref`)
// ============================================================================

pub fn exec_code_list_units(
    ws: &WorkspaceGraph,
    movie_filter: Option<&str>,
) -> Result<Vec<CodeUnitSummary>, EngineError> {
    let detailed = exec_code_list_units_detailed(ws, movie_filter)?;
    Ok(detailed
        .into_iter()
        .map(|d| CodeUnitSummary {
            uri: d.uri,
            vm: d.vm,
            name: d.name,
            content_hash: d.content_hash,
        })
        .collect())
}

/// Fast $O(1)$-per-unit listing of code units with exact bytecode/instruction weights,
/// inheritance headers, symbol bindings, line estimates, and static protection flags.
pub fn exec_code_list_units_detailed(
    ws: &WorkspaceGraph,
    movie_filter: Option<&str>,
) -> Result<Vec<CodeUnitDetailedSummary>, EngineError> {
    let target_ids: Vec<MovieId> = match movie_filter {
        Some(alias) => vec![ws.movie_id_by_alias(alias)?],
        None => ws.movie_order.clone(),
    };
    let mut units = Vec::new();
    for mid in target_ids {
        let Some(movie) = ws.movies.get(&mid) else {
            continue;
        };
        let class_bindings = build_class_to_bound_symbols(movie);

        for abc in &movie.abcs {
            for cls in list_classes(abc) {
                let code_uri = CodeUri::as3(&movie.alias, &cls.qname, None);
                let afdec_uri: AfdecUri = code_uri.clone().into();
                let hash = movie
                    .entity_hashes
                    .get(&afdec_uri)
                    .map(|fp| fp.content_hash.clone())
                    .unwrap_or_default();

                let fast = inspect_class_outline_fast(abc, cls.class_idx);
                let (
                    unit_kind,
                    bytecode_bytes,
                    instruction_count,
                    method_count,
                    field_count,
                    super_class,
                    interfaces,
                ) = match fast {
                    Some(o) => (
                        o.unit_kind.to_owned(),
                        o.metrics.bytecode_bytes,
                        o.metrics.instruction_count,
                        o.metrics.method_count,
                        o.metrics.field_count,
                        o.metrics.super_class,
                        o.metrics.interfaces,
                    ),
                    None => (
                        if cls.is_interface {
                            "interface".to_owned()
                        } else {
                            "class".to_owned()
                        },
                        0,
                        0,
                        0,
                        0,
                        None,
                        Vec::new(),
                    ),
                };

                let inst = &abc.instances[cls.class_idx];
                let cls_info = &abc.classes[cls.class_idx];
                let sem = abc.semantic_index();
                let ns_collision = sem
                    .structure
                    .class_layouts
                    .get(cls.class_idx)
                    .is_some_and(|l| !l.colliding_member_names.is_empty());
                let mut non_printable = cls.qname.bytes().any(|b| b < 0x20 || b == 0x7F);
                if !non_printable {
                    for tr in inst.traits.iter().chain(cls_info.traits.iter()) {
                        let (_, lname, _) = extract_qname_parts(abc, tr.name);
                        if lname.as_str().bytes().any(|b| b < 0x20 || b == 0x7F) {
                            non_printable = true;
                            break;
                        }
                    }
                }
                let mut flags = Vec::new();
                if ns_collision {
                    flags.push("ns_collision".to_owned());
                }
                if non_printable {
                    flags.push("non_printable_identifiers".to_owned());
                }
                let line_est = (instruction_count / 3)
                    .saturating_add(method_count.saturating_mul(4))
                    .saturating_add(field_count)
                    .saturating_add(6);
                let bound_symbols = class_bindings
                    .get(cls.qname.as_str())
                    .cloned()
                    .unwrap_or_default();

                units.push(CodeUnitDetailedSummary {
                    uri: code_uri,
                    vm: "avm2".to_owned(),
                    name: cls.qname,
                    unit_kind,
                    content_hash: hash,
                    line_estimate: line_est,
                    bytecode_bytes,
                    instruction_count,
                    method_count,
                    field_count,
                    super_class,
                    interfaces,
                    bound_symbols,
                    has_raw_blocks: false,
                    protection_flags: flags,
                });
            }

            // Also list standalone non-class ABC scripts (`__script_<abc>_<sidx>`)
            for (sidx, script) in abc.scripts.iter().enumerate() {
                let has_non_class = script
                    .traits
                    .iter()
                    .any(|t| !matches!(t.data, TraitData::Class { .. }));
                if !has_non_class && !(abc.scripts.len() == 1 && abc.instances.is_empty()) {
                    continue;
                }
                let pseudo_name = format!("__script_{}_{}", abc.abc_id.0, sidx);
                let code_uri = CodeUri::as3(&movie.alias, &pseudo_name, None);
                let afdec_uri: AfdecUri = code_uri.clone().into();
                let hash = movie
                    .entity_hashes
                    .get(&afdec_uri)
                    .map(|fp| fp.content_hash.clone())
                    .unwrap_or_default();
                let fast = inspect_script_outline_fast(abc, sidx);
                let (bytecode_bytes, instruction_count, method_count, field_count) = match fast {
                    Some(o) => (
                        o.metrics.bytecode_bytes,
                        o.metrics.instruction_count,
                        o.metrics.method_count,
                        o.metrics.field_count,
                    ),
                    None => (0, 0, 0, 0),
                };
                if bytecode_bytes == 0 && method_count == 0 && field_count == 0 {
                    continue;
                }
                let line_est = (instruction_count / 3)
                    .saturating_add(method_count.saturating_mul(3))
                    .saturating_add(field_count)
                    .saturating_add(4);
                units.push(CodeUnitDetailedSummary {
                    uri: code_uri,
                    vm: "avm2".to_owned(),
                    name: pseudo_name,
                    unit_kind: "script".to_owned(),
                    content_hash: hash,
                    line_estimate: line_est,
                    bytecode_bytes,
                    instruction_count,
                    method_count,
                    field_count,
                    super_class: None,
                    interfaces: Vec::new(),
                    bound_symbols: Vec::new(),
                    has_raw_blocks: false,
                    protection_flags: Vec::new(),
                });
            }
        }
        for u in &movie.as2_units {
            let cl = &movie.avm1_clusters[u.cluster_idx];
            let entry = &cl.entries[u.entry_idx];
            let (bytecode_bytes, instruction_count) = compute_cluster_entry_metrics(cl, entry);
            let mut flags = Vec::new();
            if cl.protection.has_tag253 {
                flags.push("tag253_cluster".to_owned());
            }
            if cl.protection.has_cross_tag_jumps {
                flags.push("cross_tag_jumps".to_owned());
            }
            if cl.protection.has_opaque_predicates {
                flags.push("opaque_predicates".to_owned());
            }
            if cl.protection.has_control_flow_flattening {
                flags.push("control_flow_flattening".to_owned());
            }
            if cl.protection.has_junk_spans {
                flags.push("unreachable_junk_bytes".to_owned());
            }
            let unit_kind = classify_as2_target_kind(&u.target).to_owned();
            let owner = as2_target_owner(&u.target);
            let bound_symbols = if owner.is_stage() {
                Vec::new()
            } else {
                vec![owner.0]
            };
            let line_est = (instruction_count / 3).saturating_add(2);
            units.push(CodeUnitDetailedSummary {
                uri: u.uri.clone(),
                vm: "avm1".to_owned(),
                name: u.uri.to_string(),
                unit_kind,
                content_hash: u.content_hash.clone(),
                line_estimate: line_est,
                bytecode_bytes,
                instruction_count,
                method_count: 1,
                field_count: 0,
                super_class: None,
                interfaces: Vec::new(),
                bound_symbols,
                has_raw_blocks: cl.protection.has_control_flow_flattening
                    || cl.protection.has_tag253,
                protection_flags: flags,
            });
        }
    }
    Ok(units)
}

/// Lists multimedia and binary data assets (`Bitmap`, `BinaryData`, `Sound`, `Font`, `Video`).
pub fn exec_asset_list(
    ws: &WorkspaceGraph,
    movie_filter: Option<&str>,
) -> Result<Vec<AssetEntryInfo>, EngineError> {
    let target_ids: Vec<MovieId> = match movie_filter {
        Some(alias) => vec![ws.movie_id_by_alias(alias)?],
        None => ws.movie_order.clone(),
    };
    let mut out = Vec::new();
    for mid in target_ids {
        let Some(movie) = ws.movies.get(&mid) else {
            continue;
        };
        let raw = movie.container.raw.as_slice();
        let mut cids: Vec<CharacterId> = movie.symbols.keys().copied().collect();
        cids.sort_unstable();
        for cid in cids {
            let entry = movie.symbols[&cid];
            let (kind_str, uri) = match entry.kind {
                SymbolKind::Bitmap => (
                    "bitmap",
                    AfdecUri {
                        movie: movie.alias.clone(),
                        entity: EntityTarget::Asset {
                            kind: AssetUriKind::Bitmap,
                            id: cid,
                        },
                    },
                ),
                SymbolKind::Sound => (
                    "sound",
                    AfdecUri {
                        movie: movie.alias.clone(),
                        entity: EntityTarget::Asset {
                            kind: AssetUriKind::Sound,
                            id: cid,
                        },
                    },
                ),
                SymbolKind::Font => (
                    "font",
                    AfdecUri {
                        movie: movie.alias.clone(),
                        entity: EntityTarget::Asset {
                            kind: AssetUriKind::Font,
                            id: cid,
                        },
                    },
                ),
                SymbolKind::Video => (
                    "video",
                    AfdecUri {
                        movie: movie.alias.clone(),
                        entity: EntityTarget::Asset {
                            kind: AssetUriKind::Video,
                            id: cid,
                        },
                    },
                ),
                SymbolKind::BinaryData => (
                    "binary",
                    AfdecUri {
                        movie: movie.alias.clone(),
                        entity: EntityTarget::Binary(cid),
                    },
                ),
                _ => continue,
            };
            let byte_len = movie
                .container
                .tags
                .get(entry.tag_index)
                .map(|slot| match &slot.payload {
                    TagPayload::Opaque { span, owned, .. } => {
                        owned.as_deref().map_or(span.len() as usize, |v| v.len())
                    }
                    TagPayload::Parsed(typed) => match &**typed {
                        TypedTag::DefineBinaryData(b) => b.data.as_slice(raw).len(),
                        TypedTag::DefineBitsLossless(b) => b.zlib_bitmap_data.as_slice(raw).len(),
                        TypedTag::DefineBits(b) => b.jpeg_data.as_slice(raw).len(),
                        TypedTag::DefineBitsJpeg2(b) => b.image_data.as_slice(raw).len(),
                        TypedTag::DefineBitsJpeg3(b) => b.image_data.as_slice(raw).len(),
                        TypedTag::DefineBitsJpeg4(b) => b.image_data.as_slice(raw).len(),
                        _ => slot.origin.map_or(0, |o| o.body_span.len() as usize),
                    },
                })
                .unwrap_or(0);
            out.push(AssetEntryInfo {
                uri,
                movie: movie.alias.clone(),
                character_id: cid,
                kind: kind_str.to_owned(),
                byte_len,
                as3_class: movie.as3_symbol_bindings.get(&cid).cloned(),
                export_names: movie.as2_exports.get(&cid).cloned().unwrap_or_default(),
            });
        }
    }
    Ok(out)
}

fn resolve_asset_id(movie: &MovieSnapshot, uri: &AfdecUri) -> Result<CharacterId, EngineError> {
    let missing = || EngineError::UriNotFound {
        uri: uri.to_string(),
        suggestions: Vec::new(),
    };
    let (cid, expected) = match &uri.entity {
        EntityTarget::Binary(id) => (*id, Some(SymbolKind::BinaryData)),
        EntityTarget::Asset { id, kind } => (
            *id,
            Some(match kind {
                AssetUriKind::Bitmap => SymbolKind::Bitmap,
                AssetUriKind::Sound => SymbolKind::Sound,
                AssetUriKind::Font => SymbolKind::Font,
                AssetUriKind::Video => SymbolKind::Video,
            }),
        ),
        EntityTarget::Symbol(sel) => (
            movie.resolve_symbol_target(&SymbolTarget::Symbol(sel.clone()))?,
            None,
        ),
        _ => return Err(missing()),
    };
    let actual = movie.symbols.get(&cid).ok_or_else(missing)?.kind;
    let matches = expected.map_or_else(
        || {
            matches!(
                actual,
                SymbolKind::BinaryData
                    | SymbolKind::Bitmap
                    | SymbolKind::Sound
                    | SymbolKind::Font
                    | SymbolKind::Video
            )
        },
        |kind| kind == actual,
    );
    matches.then_some(cid).ok_or_else(missing)
}

/// Reads an asset (`swf://<m>/binary/<id>`, `swf://<m>/asset/<kind>/<id>`, or `swf://<m>/symbol/<sel>`).
pub fn exec_asset_read(
    ws: &WorkspaceGraph,
    uri: &AfdecUri,
    inflate_zlib: bool,
) -> Result<AssetReadOutput, EngineError> {
    let movie = ws.movie_by_alias(&uri.movie)?;
    let cid = resolve_asset_id(movie, uri)?;
    let entry = &movie.symbols[&cid];
    let slot = movie
        .container
        .tags
        .get(entry.tag_index)
        .ok_or_else(|| EngineError::UriNotFound {
            uri: uri.to_string(),
            suggestions: Vec::new(),
        })?;
    let raw = movie.container.raw.as_slice();

    if entry.kind == SymbolKind::Bitmap {
        let pixmap = decode_movie_bitmap(movie, cid).ok_or_else(|| {
            EngineError::VisualGeometry(format!("failed to decode bitmap {cid}"))
        })?;
        let mut straight = vec![0u8; (pixmap.width() * pixmap.height() * 4) as usize];
        for (dst, src) in straight
            .chunks_exact_mut(4)
            .zip(pixmap.data().chunks_exact(4))
        {
            let a = src[3];
            if a == 0 {
                dst.copy_from_slice(&[0, 0, 0, 0]);
            } else if a == 255 {
                dst.copy_from_slice(src);
            } else {
                let af = f32::from(a) / 255.0;
                dst[0] = (f32::from(src[0]) / af).round().clamp(0.0, 255.0) as u8;
                dst[1] = (f32::from(src[1]) / af).round().clamp(0.0, 255.0) as u8;
                dst[2] = (f32::from(src[2]) / af).round().clamp(0.0, 255.0) as u8;
                dst[3] = a;
            }
        }
        let png_bytes = encode_rgba8_png(pixmap.width(), pixmap.height(), &straight)?;
        return Ok(AssetReadOutput {
            uri: uri.clone(),
            character_id: cid,
            mime_type: "image/png".to_owned(),
            bytes: png_bytes,
        });
    }

    let raw_bytes: Vec<u8> = match &slot.payload {
        TagPayload::Parsed(typed) => match &**typed {
            TypedTag::DefineBinaryData(bd) => bd.data.as_slice(raw).to_vec(),
            _ => slot
                .origin
                .map(|o| o.body_span.slice(raw).to_vec())
                .unwrap_or_default(),
        },
        TagPayload::Opaque { span, owned, .. } => owned
            .as_deref()
            .unwrap_or_else(|| span.slice(raw))
            .to_vec(),
    };

    let final_bytes = if inflate_zlib {
        decompress_zlib_payload(&raw_bytes, 64 * 1024 * 1024)?
    } else {
        raw_bytes
    };

    let mime_type = match entry.kind {
        SymbolKind::Sound => "audio/octet-stream",
        SymbolKind::Font => "font/swf",
        SymbolKind::Video => "video/swf",
        _ => {
            if std::str::from_utf8(&final_bytes).is_ok() {
                "text/plain; charset=utf-8"
            } else {
                "application/octet-stream"
            }
        }
    };

    Ok(AssetReadOutput {
        uri: uri.clone(),
        character_id: cid,
        mime_type: mime_type.to_owned(),
        bytes: final_bytes,
    })
}

pub fn exec_code_read(
    ws: &WorkspaceGraph,
    uri: &CodeUri,
    format: CodeReadFormat,
) -> Result<CodeReadOutput, EngineError> {
    let movie = ws.movie_by_alias(&uri.movie)?;
    let afdec_uri = fingerprint_uri(movie, uri)?;
    let content_hash = movie
        .entity_hashes
        .get(&afdec_uri)
        .map(|fp| fp.content_hash.clone())
        .unwrap_or_default();

    match &uri.target {
        CodeTarget::As3 { class_name, member } => {
            if let Some(anchor) = member.as_deref() {
                let (abc_idx, _cidx, midx) = movie
                    .resolve_as3_method(class_name, Some(anchor))
                    .ok_or_else(|| EngineError::UriNotFound {
                        uri: uri.to_string(),
                        suggestions: suggest_as3_member_uris(movie, class_name, anchor),
                    })?;
                let abc = &movie.abcs[abc_idx];
                let (bytecode_bytes, instruction_count) = match abc.body_for_method(midx) {
                    Some((_, body)) => {
                        let bytes = body.code_bytes(&abc.backing_bytes);
                        let ic = decode_instructions(bytes)
                            .map(|v| v.len() as u32)
                            .unwrap_or(0);
                        (bytes.len() as u32, ic)
                    }
                    None => (0, 0),
                };
                match format {
                    CodeReadFormat::Decompiled => {
                        let dec = decompile_method(abc, midx)?;
                        let total_l = (dec.source.lines().count() as u32).max(1);
                        let sig = dec
                            .source
                            .lines()
                            .find(|l| !l.trim().is_empty())
                            .map(|l| l.trim().trim_end_matches('{').trim().to_owned())
                            .unwrap_or_else(|| anchor.to_owned());
                        let outline = Some(CodeUnitOutline {
                            unit_kind: "method".to_owned(),
                            super_class: None,
                            interfaces: Vec::new(),
                            bound_symbols: Vec::new(),
                            members: vec![CodeOutlineMember {
                                kind: "method".to_owned(),
                                name: anchor.to_owned(),
                                signature: sig,
                                is_static: false,
                                visibility: "public".to_owned(),
                                member_uri: Some(uri.clone()),
                                bytecode_bytes,
                                instruction_count,
                                line_span: Some([1, total_l]),
                            }],
                        });
                        Ok(CodeReadOutput {
                            uri: uri.clone(),
                            format,
                            content: dec.source,
                            content_hash,
                            raw_block_count: dec.raw_block_count,
                            bytecode_bytes,
                            instruction_count,
                            outline,
                        })
                    }
                    CodeReadFormat::Outline => {
                        let dec = decompile_method(abc, midx)?;
                        let sig = dec
                            .source
                            .lines()
                            .find(|l| !l.trim().is_empty())
                            .map(|l| l.trim().trim_end_matches('{').trim().to_owned())
                            .unwrap_or_else(|| anchor.to_owned());
                        let summary_line =
                            format!("{sig}; // {bytecode_bytes}B, {instruction_count} ops");
                        let outline = Some(CodeUnitOutline {
                            unit_kind: "method".to_owned(),
                            super_class: None,
                            interfaces: Vec::new(),
                            bound_symbols: Vec::new(),
                            members: vec![CodeOutlineMember {
                                kind: "method".to_owned(),
                                name: anchor.to_owned(),
                                signature: sig,
                                is_static: false,
                                visibility: "public".to_owned(),
                                member_uri: Some(uri.clone()),
                                bytecode_bytes,
                                instruction_count,
                                line_span: Some([1, 1]),
                            }],
                        });
                        Ok(CodeReadOutput {
                            uri: uri.clone(),
                            format,
                            content: summary_line,
                            content_hash,
                            raw_block_count: dec.raw_block_count,
                            bytecode_bytes,
                            instruction_count,
                            outline,
                        })
                    }
                    CodeReadFormat::IrCfg => {
                        let (_, body) = abc.body_for_method(midx).ok_or_else(|| {
                            EngineError::UriNotFound {
                                uri: uri.to_string(),
                                suggestions: Vec::new(),
                            }
                        })?;
                        let bytes = body.code_bytes(&abc.backing_bytes);
                        let instrs = decode_instructions(bytes)?;
                        let cfg = build_cfg(instrs, bytes.len() as u32, &body.exceptions);
                        Ok(CodeReadOutput {
                            uri: uri.clone(),
                            format,
                            content: format!("{cfg:#?}"),
                            content_hash,
                            raw_block_count: 0,
                            bytecode_bytes,
                            instruction_count,
                            outline: None,
                        })
                    }
                    CodeReadFormat::RawPcode => {
                        let (_, body) = abc.body_for_method(midx).ok_or_else(|| {
                            EngineError::UriNotFound {
                                uri: uri.to_string(),
                                suggestions: Vec::new(),
                            }
                        })?;
                        let instrs = decode_instructions(body.code_bytes(&abc.backing_bytes))?;
                        let mut text = String::new();
                        for ins in &instrs {
                            use std::fmt::Write as _;
                            let _ = writeln!(&mut text, "{:04}: {:?}", ins.offset, ins.op);
                        }
                        Ok(CodeReadOutput {
                            uri: uri.clone(),
                            format,
                            content: text,
                            content_hash,
                            raw_block_count: 0,
                            bytecode_bytes,
                            instruction_count,
                            outline: None,
                        })
                    }
                }
            } else if let Some((abc_idx, cidx)) = movie.find_as3_class(class_name) {
                let abc = &movie.abcs[abc_idx];
                let class_bindings = build_class_to_bound_symbols(movie);
                let bound_symbols = class_bindings
                    .get(class_name.as_str())
                    .cloned()
                    .unwrap_or_default();
                let fast_outline = inspect_class_outline_fast(abc, cidx);
                let (bytecode_bytes, instruction_count) = fast_outline
                    .as_ref()
                    .map(|o| (o.metrics.bytecode_bytes, o.metrics.instruction_count))
                    .unwrap_or((0, 0));

                match format {
                    CodeReadFormat::Decompiled => {
                        let dec = decompile_class(abc, cidx)?;
                        let outline = fast_outline.map(|fo| {
                            build_code_unit_outline_from_avm2(
                                &movie.alias,
                                class_name,
                                &fo,
                                bound_symbols,
                                Some(&dec.source),
                            )
                        });
                        Ok(CodeReadOutput {
                            uri: uri.clone(),
                            format,
                            content: dec.source,
                            content_hash,
                            raw_block_count: dec.raw_block_count,
                            bytecode_bytes,
                            instruction_count,
                            outline,
                        })
                    }
                    CodeReadFormat::Outline => {
                        let (skeleton, outline) = match fast_outline {
                            Some(fo) => {
                                let (sk, out) = render_avm2_outline_skeleton(
                                    &movie.alias,
                                    class_name,
                                    &fo,
                                    bound_symbols,
                                );
                                (sk, Some(out))
                            }
                            None => (String::new(), None),
                        };
                        Ok(CodeReadOutput {
                            uri: uri.clone(),
                            format,
                            content: skeleton,
                            content_hash,
                            raw_block_count: 0,
                            bytecode_bytes,
                            instruction_count,
                            outline,
                        })
                    }
                    CodeReadFormat::RawPcode | CodeReadFormat::IrCfg => {
                        let text = dump_avm2_class_pcode_or_cfg(abc, cidx, format)?;
                        let outline = fast_outline.map(|fo| {
                            build_code_unit_outline_from_avm2(
                                &movie.alias,
                                class_name,
                                &fo,
                                bound_symbols,
                                None,
                            )
                        });
                        Ok(CodeReadOutput {
                            uri: uri.clone(),
                            format,
                            content: text,
                            content_hash,
                            raw_block_count: 0,
                            bytecode_bytes,
                            instruction_count,
                            outline,
                        })
                    }
                }
            } else if let Some((abc_idx, sidx)) = movie.find_as3_script(class_name) {
                let abc = &movie.abcs[abc_idx];
                let fast_outline = inspect_script_outline_fast(abc, sidx);
                let (bytecode_bytes, instruction_count) = fast_outline
                    .as_ref()
                    .map(|o| (o.metrics.bytecode_bytes, o.metrics.instruction_count))
                    .unwrap_or((0, 0));
                match format {
                    CodeReadFormat::Decompiled => {
                        let dec = decompile_script(abc, sidx)?;
                        let outline = fast_outline.map(|fo| {
                            build_code_unit_outline_from_avm2(
                                &movie.alias,
                                class_name,
                                &fo,
                                Vec::new(),
                                None,
                            )
                        });
                        Ok(CodeReadOutput {
                            uri: uri.clone(),
                            format,
                            content: dec.source,
                            content_hash,
                            raw_block_count: dec.raw_block_count,
                            bytecode_bytes,
                            instruction_count,
                            outline,
                        })
                    }
                    CodeReadFormat::Outline => {
                        let (skeleton, outline) = match fast_outline {
                            Some(fo) => {
                                let (sk, out) = render_avm2_outline_skeleton(
                                    &movie.alias,
                                    class_name,
                                    &fo,
                                    Vec::new(),
                                );
                                (sk, Some(out))
                            }
                            None => (String::new(), None),
                        };
                        Ok(CodeReadOutput {
                            uri: uri.clone(),
                            format,
                            content: skeleton,
                            content_hash,
                            raw_block_count: 0,
                            bytecode_bytes,
                            instruction_count,
                            outline,
                        })
                    }
                    CodeReadFormat::RawPcode | CodeReadFormat::IrCfg => {
                        let sc = &abc.scripts[sidx];
                        let mut text = String::new();
                        let mut mlist = vec![("sinit".to_owned(), sc.init)];
                        for tr in &sc.traits {
                            let (_, lname, _) = extract_qname_parts(abc, tr.name);
                            match tr.data {
                                TraitData::Method { method, .. }
                                | TraitData::Getter { method, .. }
                                | TraitData::Setter { method, .. }
                                | TraitData::Function { function: method, .. } => {
                                    mlist.push((lname.as_str().to_owned(), method));
                                }
                                _ => {}
                            }
                        }
                        for (label, midx) in mlist {
                            let Some((_, body)) = abc.body_for_method(midx) else {
                                continue;
                            };
                            use std::fmt::Write as _;
                            if !text.is_empty() {
                                text.push('\n');
                            }
                            let _ = writeln!(&mut text, "// === #{label} ===");
                            let bytes = body.code_bytes(&abc.backing_bytes);
                            let instrs = decode_instructions(bytes)?;
                            if format == CodeReadFormat::RawPcode {
                                for ins in &instrs {
                                    let _ = writeln!(&mut text, "{:04}: {:?}", ins.offset, ins.op);
                                }
                            } else {
                                let cfg = build_cfg(instrs, bytes.len() as u32, &body.exceptions);
                                let _ = writeln!(&mut text, "{cfg:#?}");
                            }
                        }
                        Ok(CodeReadOutput {
                            uri: uri.clone(),
                            format,
                            content: text,
                            content_hash,
                            raw_block_count: 0,
                            bytecode_bytes,
                            instruction_count,
                            outline: None,
                        })
                    }
                }
            } else {
                Err(EngineError::UriNotFound {
                    uri: uri.to_string(),
                    suggestions: suggest_as3_class_uris(movie, class_name),
                })
            }
        }
        CodeTarget::As2(as2_target) => {
            let &uid = movie.as2_target_to_unit.get(as2_target).ok_or_else(|| {
                EngineError::UriNotFound {
                    uri: uri.to_string(),
                    suggestions: suggest_as2_unit_uris(movie, as2_target),
                }
            })?;
            let unit = &movie.as2_units[uid.0 as usize];
            let cluster = &movie.avm1_clusters[unit.cluster_idx];
            let entry = &cluster.entries[unit.entry_idx];
            let (bytecode_bytes, instruction_count) = compute_cluster_entry_metrics(cluster, entry);
            let owner = as2_target_owner(as2_target);
            let bound_symbols = if owner.is_stage() {
                Vec::new()
            } else {
                vec![owner.0]
            };

            match format {
                CodeReadFormat::Decompiled => {
                    let dec =
                        decompile_cluster_entry_with_codepage(cluster, entry, movie.legacy_codepage);
                    let outline = Some(build_as2_unit_outline(
                        as2_target,
                        &dec.program,
                        &dec.source,
                        bound_symbols,
                        bytecode_bytes,
                        instruction_count,
                    ));
                    Ok(CodeReadOutput {
                        uri: uri.clone(),
                        format,
                        content: dec.source,
                        content_hash,
                        raw_block_count: dec.raw_block_count,
                        bytecode_bytes,
                        instruction_count,
                        outline,
                    })
                }
                CodeReadFormat::Outline => {
                    let dec =
                        decompile_cluster_entry_with_codepage(cluster, entry, movie.legacy_codepage);
                    let mut outline = build_as2_unit_outline(
                        as2_target,
                        &dec.program,
                        &dec.source,
                        bound_symbols,
                        bytecode_bytes,
                        instruction_count,
                    );
                    let mut skeleton = String::new();
                    for (idx, m) in outline.members.iter_mut().enumerate() {
                        use std::fmt::Write as _;
                        let line_1 = (idx as u32) + 1;
                        m.line_span = Some([line_1, line_1]);
                        let _ = writeln!(&mut skeleton, "{};", m.signature);
                    }
                    if skeleton.is_empty() {
                        skeleton = format!(
                            "// {} ({bytecode_bytes}B, {instruction_count} ops)",
                            classify_as2_target_kind(as2_target)
                        );
                    }
                    Ok(CodeReadOutput {
                        uri: uri.clone(),
                        format,
                        content: skeleton,
                        content_hash,
                        raw_block_count: dec.raw_block_count,
                        bytecode_bytes,
                        instruction_count,
                        outline: Some(outline),
                    })
                }
                CodeReadFormat::IrCfg => {
                    let content = match &cluster.cfg {
                        Some(cfg) => {
                            let reachable = collect_avm1_entry_reachable_pcs(cfg, entry.entry_offset);
                            let mut text = String::new();
                            for blk in &cfg.blocks {
                                if reachable.contains(&blk.start_offset) {
                                    use std::fmt::Write as _;
                                    let _ = writeln!(&mut text, "Block {:?}: {blk:#?}", blk.id);
                                }
                            }
                            text
                        }
                        None => String::new(),
                    };
                    Ok(CodeReadOutput {
                        uri: uri.clone(),
                        format,
                        content,
                        content_hash,
                        raw_block_count: 0,
                        bytecode_bytes,
                        instruction_count,
                        outline: None,
                    })
                }
                CodeReadFormat::RawPcode => {
                    let mut text = String::new();
                    if let Some(ref cfg) = cluster.cfg {
                        let reachable = collect_avm1_entry_reachable_pcs(cfg, entry.entry_offset);
                        for (&off, act) in &cfg.instructions {
                            if reachable.contains(&off) {
                                use std::fmt::Write as _;
                                let _ = writeln!(&mut text, "{off:04}: {:?}", act.action);
                            }
                        }
                    }
                    Ok(CodeReadOutput {
                        uri: uri.clone(),
                        format,
                        content: text,
                        content_hash,
                        raw_block_count: 0,
                        bytecode_bytes,
                        instruction_count,
                        outline: None,
                    })
                }
            }
        }
    }
}

pub fn exec_graph_search(
    ws: &WorkspaceGraph,
    query: &str,
    scope: SearchScope,
    movie_filter: Option<&str>,
    limit: usize,
) -> Result<Vec<SearchHit>, EngineError> {
    let scopes = match scope {
        SearchScope::All => None,
        SearchScope::Classes | SearchScope::Methods => Some(vec![afdec_graph::GraphSearchScope::Code]),
        SearchScope::Symbols | SearchScope::Exports => {
            Some(vec![afdec_graph::GraphSearchScope::Symbol])
        }
        SearchScope::Strings => Some(vec![
            afdec_graph::GraphSearchScope::Constant,
            afdec_graph::GraphSearchScope::Text,
        ]),
    };
    let out = afdec_graph::search_workspace(
        ws,
        &afdec_graph::GraphSearchOptions {
            query: query.to_owned(),
            regex: false,
            case_insensitive: true,
            scopes,
            movie_filter: movie_filter.map(str::to_owned),
        },
    )?;
    let max_hits = if limit == 0 { usize::MAX } else { limit };
    Ok(out
        .hits
        .into_iter()
        .take(max_hits)
        .map(|h| SearchHit {
            uri: h.uri,
            category: h.kind,
            label: h.snippet.clone(),
            snippet: Some(h.snippet),
        })
        .collect())
}

pub fn exec_graph_xref(
    ws: &WorkspaceGraph,
    req: &GraphXrefRequest,
) -> Result<GraphXrefOutput, EngineError> {
    let origin = ws.resolve_xref_target(&req.uri)?;
    let canonical_origin = ws.format_xref_node(&origin);
    let max_depth = req.depth.max(1);
    let seeds = ws.expand_xref_seed_nodes(&origin);

    let mut visited: FxHashSet<XrefNodeId> = FxHashSet::default();
    let mut queue: VecDeque<(XrefNodeId, u32)> = VecDeque::new();
    let mut seen_edges: FxHashSet<(XrefNodeId, XrefNodeId, XrefEdgeKind)> = FxHashSet::default();
    let mut edges_out = Vec::new();

    for seed in seeds {
        if visited.insert(seed.clone()) {
            queue.push_back((seed, 0));
        }
    }

    while let Some((node, cur_depth)) = queue.pop_front() {
        if cur_depth >= max_depth {
            continue;
        }
        let q = XrefQuery {
            root: node.clone(),
            direction: req.direction,
            edge_kinds: if req.edge_kinds.is_empty() {
                None
            } else {
                Some(req.edge_kinds.clone())
            },
            depth: 1,
            limit: usize::MAX,
        };
        let res = ws.query_xref(&q);
        for edge in res.edges {
            let key = (edge.from.clone(), edge.to.clone(), edge.kind);
            if !seen_edges.insert(key) {
                continue;
            }
            let next_node = if edge.from == node {
                edge.to.clone()
            } else {
                edge.from.clone()
            };
            edges_out.push(GraphXrefEdgeView {
                hop: cur_depth + 1,
                from_uri: ws.format_xref_node(&edge.from),
                to_uri: ws.format_xref_node(&edge.to),
                kind: edge.kind,
                location_hint: edge.location_hint,
            });
            if cur_depth + 1 < max_depth && visited.insert(next_node.clone()) {
                queue.push_back((next_node, cur_depth + 1));
            }
        }
    }

    Ok(GraphXrefOutput {
        origin_uri: canonical_origin,
        depth: max_depth,
        edges: edges_out,
    })
}

// ============================================================================
// Internal SWF Tag Sync Helpers
// ============================================================================

fn upsert_symbol_class_binding(
    working: &mut MovieSnapshot,
    cid: CharacterId,
    class_name: Option<&str>,
) {
    // Strip existing bindings for `cid` across all SymbolClass tags
    for slot in &mut working.container.tags {
        if let TagPayload::Parsed(ref mut typed) = slot.payload {
            if matches!(&**typed, TypedTag::SymbolClass(sc) if sc.symbols.iter().any(|e| e.id == cid)) {
                if let TypedTag::SymbolClass(ref mut sc) = *Arc::make_mut(typed) {
                    sc.symbols.retain(|e| e.id != cid);
                    slot.dirty = true;
                }
            }
        }
    }
    working
        .container
        .tags
        .retain(|s| !matches!(&s.payload, TagPayload::Parsed(t) if matches!(&**t, TypedTag::SymbolClass(sc) if sc.symbols.is_empty())));

    if let Some(cls) = class_name.map(str::trim).filter(|s| !s.is_empty()) {
        working.as3_symbol_bindings.insert(cid, cls.to_owned());
        let defining_abc_slot = working
            .find_as3_class(cls)
            .and_then(|(ai, _)| working.abcs.get(ai).map(|a| a.tag_slot));
        // Place after symbol definition and after its defining DoABC tag, on that same frame!
        let mut min_pos = 0usize;
        for (i, slot) in working.container.tags.iter().enumerate() {
            let is_dep_abc = match defining_abc_slot {
                Some(target_slot) => slot.slot_id == target_slot,
                None => matches!(slot.code, tag_code::DO_ABC | tag_code::DO_ABC2),
            };
            if slot.defined_ids().contains(&cid) || is_dep_abc {
                min_pos = min_pos.max(i + 1);
            }
        }
        let next_show = working
            .container
            .tags
            .iter()
            .enumerate()
            .skip(min_pos)
            .find_map(|(i, s)| (s.code == tag_code::SHOW_FRAME).then_some(i));
        let frame_bound = next_show.unwrap_or(working.container.tags.len());
        let existing_in_frame = working
            .container
            .tags
            .iter()
            .enumerate()
            .take(frame_bound)
            .skip(min_pos)
            .find_map(|(i, s)| (s.code == tag_code::SYMBOL_CLASS).then_some(i));
        if let Some(idx) = existing_in_frame {
            let slot = &mut working.container.tags[idx];
            if let TagPayload::Parsed(ref mut typed) = slot.payload {
                if matches!(&**typed, TypedTag::SymbolClass(_)) {
                    if let TypedTag::SymbolClass(ref mut sc) = *Arc::make_mut(typed) {
                        sc.symbols.push(AssetExport {
                            id: cid,
                            name: SwfString::from_utf8(cls),
                        });
                        slot.dirty = true;
                    }
                }
            }
        } else {
            let insert_at =
                next_show.unwrap_or_else(|| working.container.tags.len().saturating_sub(1));
            let sid = working.container.next_root_slot_id();
            working.container.insert_tag_respecting_clusters(
                insert_at,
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
    } else {
        working.as3_symbol_bindings.remove(&cid);
    }
    reindex_all_symbol_slots(working);
}

fn upsert_export_assets_binding(
    working: &mut MovieSnapshot,
    cid: CharacterId,
    export_name: Option<&str>,
) {
    for slot in &mut working.container.tags {
        if let TagPayload::Parsed(ref mut typed) = slot.payload {
            if matches!(&**typed, TypedTag::ExportAssets(ea) if ea.exports.iter().any(|e| e.id == cid)) {
                if let TypedTag::ExportAssets(ref mut ea) = *Arc::make_mut(typed) {
                    ea.exports.retain(|e| e.id != cid);
                    slot.dirty = true;
                }
            }
        }
    }
    working
        .container
        .tags
        .retain(|s| !matches!(&s.payload, TagPayload::Parsed(t) if matches!(&**t, TypedTag::ExportAssets(ea) if ea.exports.is_empty())));

    if let Some(exp) = export_name.map(str::trim).filter(|s| !s.is_empty()) {
        working.as2_exports.insert(cid, vec![exp.to_owned()]);
        let min_pos = working
            .container
            .tags
            .iter()
            .position(|s| s.defined_ids().contains(&cid))
            .map(|p| p + 1)
            .unwrap_or(1);
        let sid = working.container.next_root_slot_id();
        working.container.insert_tag_respecting_clusters(
            min_pos,
            TagSlot::new_parsed(
                sid,
                TypedTag::ExportAssets(ExportAssetsTag {
                    exports: vec![AssetExport {
                        id: cid,
                        name: SwfString::encode_for_codepage(exp, working.legacy_codepage),
                    }],
                }),
            ),
        );
    } else {
        working.as2_exports.remove(&cid);
    }
    reindex_all_symbol_slots(working);
}

fn remove_scaling_grid_tag(working: &mut MovieSnapshot, cid: CharacterId) {
    working.container.tags.retain(|slot| {
        if let TagPayload::Parsed(ref typed) = slot.payload {
            if let TypedTag::DefineScalingGrid(g) = &**typed {
                return g.character_id != cid;
            }
        }
        true
    });
}

fn reindex_all_symbol_slots(working: &mut MovieSnapshot) {
    for (idx, slot) in working.container.tags.iter().enumerate() {
        for cid in slot.defined_ids() {
            if let Some(ent) = working.symbols.get_mut(&cid) {
                ent.tag_index = idx;
                ent.slot_id = slot.slot_id;
            } else {
                let kind = match &slot.payload {
                    TagPayload::Parsed(t) => match &**t {
                        TypedTag::DefineShape(_) => SymbolKind::Shape,
                        TypedTag::DefineMorphShape(_) => SymbolKind::MorphShape,
                        TypedTag::DefineSprite(_) => SymbolKind::Sprite,
                        TypedTag::DefineButton(_) | TypedTag::DefineButton2(_) => {
                            SymbolKind::Button
                        }
                        TypedTag::DefineEditText(_) => SymbolKind::EditText,
                        TypedTag::DefineText(_) => SymbolKind::StaticText,
                        TypedTag::DefineFont(_) | TypedTag::DefineFont2(_) => SymbolKind::Font,
                        TypedTag::DefineBits(_)
                        | TypedTag::DefineBitsJpeg2(_)
                        | TypedTag::DefineBitsJpeg3(_)
                        | TypedTag::DefineBitsJpeg4(_)
                        | TypedTag::DefineBitsLossless(_) => SymbolKind::Bitmap,
                        TypedTag::DefineBinaryData(_) => SymbolKind::BinaryData,
                        TypedTag::ImportAssets(_) => SymbolKind::ImportedExternal,
                        _ => SymbolKind::BinaryData,
                    },
                    TagPayload::Opaque { .. } => match slot.code {
                        tag_code::DEFINE_SOUND => SymbolKind::Sound,
                        tag_code::DEFINE_VIDEO_STREAM | tag_code::DEFINE_VIDEO => SymbolKind::Video,
                        tag_code::DEFINE_FONT
                        | tag_code::DEFINE_FONT2
                        | tag_code::DEFINE_FONT3
                        | tag_code::DEFINE_FONT4 => SymbolKind::Font,
                        _ => SymbolKind::BinaryData,
                    },
                };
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

fn build_class_to_bound_symbols(movie: &MovieSnapshot) -> FxHashMap<&str, Vec<u16>> {
    let mut map: FxHashMap<&str, Vec<u16>> = FxHashMap::default();
    for (&cid, classes) in &movie.as3_all_symbol_bindings {
        for cls in classes {
            let entry = map.entry(cls.as_str()).or_default();
            if !entry.contains(&cid.0) {
                entry.push(cid.0);
            }
        }
    }
    for (&cid, cls) in &movie.as3_symbol_bindings {
        let entry = map.entry(cls.as_str()).or_default();
        if !entry.contains(&cid.0) {
            entry.push(cid.0);
        }
    }
    for list in map.values_mut() {
        list.sort_unstable();
    }
    map
}

fn classify_as2_target_kind(target: &As2Target) -> &'static str {
    match target {
        As2Target::RootFrameAction { .. } | As2Target::SymbolFrameAction { .. } => {
            "as2_frame_script"
        }
        As2Target::SymbolInit { .. } => "as2_init_action",
        As2Target::ButtonCond { .. } => "as2_button_cond",
        As2Target::RootClipEvent { .. } | As2Target::SymbolClipEvent { .. } => "as2_clip_event",
    }
}

fn build_code_unit_outline_from_avm2(
    movie_alias: &str,
    unit_qname: &str,
    fo: &Avm2UnitOutline,
    bound_symbols: Vec<u16>,
    decompiled_source: Option<&str>,
) -> CodeUnitOutline {
    let short_name = unit_qname.rsplit('.').next().unwrap_or(unit_qname);
    let spans = decompiled_source
        .map(|src| index_as3_printed_member_lines(src, short_name, &fo.members))
        .unwrap_or_default();
    let mut span_by_anchor: FxHashMap<String, [u32; 2]> = FxHashMap::default();
    for sp in spans {
        span_by_anchor.insert(sp.anchor, [sp.start_line, sp.end_line]);
    }

    let mut members = Vec::with_capacity(fo.members.len());
    for m in &fo.members {
        let bare = m
            .name
            .strip_prefix("get:")
            .or_else(|| m.name.strip_prefix("set:"))
            .unwrap_or(&m.name);
        let anchored_bare = match m.ns_anchor {
            Some(ns) => format!("{bare}@ns{ns}"),
            None => bare.to_owned(),
        };
        let anchor = match m.kind {
            "constructor" => Some("constructor".to_owned()),
            "cinit" => Some("cinit".to_owned()),
            "sinit" => Some("sinit".to_owned()),
            "getter" => Some(format!("get:{anchored_bare}")),
            "setter" => Some(format!("set:{anchored_bare}")),
            "method" | "function" => Some(anchored_bare.clone()),
            _ => None,
        };
        let line_span = anchor
            .as_ref()
            .and_then(|a| span_by_anchor.get(a).copied())
            .or_else(|| span_by_anchor.get(&anchored_bare).copied());
        let member_uri = anchor.map(|a| CodeUri::as3(movie_alias, unit_qname, Some(a)));
        members.push(CodeOutlineMember {
            kind: m.kind.to_owned(),
            name: m.name.clone(),
            signature: m.signature.clone(),
            is_static: m.is_static,
            visibility: m.visibility.to_owned(),
            member_uri,
            bytecode_bytes: m.bytecode_bytes,
            instruction_count: m.instruction_count,
            line_span,
        });
    }

    CodeUnitOutline {
        unit_kind: fo.unit_kind.to_owned(),
        super_class: fo.metrics.super_class.clone(),
        interfaces: fo.metrics.interfaces.clone(),
        bound_symbols,
        members,
    }
}

fn render_avm2_outline_skeleton(
    movie_alias: &str,
    unit_qname: &str,
    fo: &Avm2UnitOutline,
    bound_symbols: Vec<u16>,
) -> (String, CodeUnitOutline) {
    use std::fmt::Write as _;
    let mut outline =
        build_code_unit_outline_from_avm2(movie_alias, unit_qname, fo, bound_symbols, None);
    let mut out = String::new();
    let mut line_no: u32 = 1;

    if fo.unit_kind == "script" {
        let _ = writeln!(&mut out, "// script {unit_qname}");
        line_no += 1;
        for m in &mut outline.members {
            m.line_span = Some([line_no, line_no]);
            if m.bytecode_bytes > 0 {
                let _ = writeln!(
                    &mut out,
                    "{}; // {}B, {} ops",
                    m.signature, m.bytecode_bytes, m.instruction_count
                );
            } else {
                let _ = writeln!(&mut out, "{};", m.signature);
            }
            line_no += 1;
        }
        return (out, outline);
    }

    if fo.package.is_empty() {
        let _ = writeln!(&mut out, "package {{");
    } else {
        let _ = writeln!(&mut out, "package {} {{", fo.package);
    }
    line_no += 1;

    let mut header = format!("    public {} {}", fo.unit_kind, fo.name);
    if let Some(ref sup) = fo.metrics.super_class {
        let _ = write!(&mut header, " extends {sup}");
    }
    if !fo.metrics.interfaces.is_empty() {
        let kw = if fo.unit_kind == "interface" {
            "extends"
        } else {
            "implements"
        };
        let _ = write!(&mut header, " {kw} {}", fo.metrics.interfaces.join(", "));
    }
    let _ = writeln!(&mut out, "{header} {{");
    line_no += 1;

    for m in &mut outline.members {
        m.line_span = Some([line_no, line_no]);
        if m.bytecode_bytes > 0 {
            let _ = writeln!(
                &mut out,
                "        {}; // {}B, {} ops",
                m.signature, m.bytecode_bytes, m.instruction_count
            );
        } else {
            let _ = writeln!(&mut out, "        {};", m.signature);
        }
        line_no += 1;
    }

    let _ = writeln!(&mut out, "    }}");
    let _ = writeln!(&mut out, "}}");
    (out, outline)
}

fn dump_avm2_class_pcode_or_cfg(
    abc: &AbcFileSnapshot,
    cidx: usize,
    format: CodeReadFormat,
) -> Result<String, EngineError> {
    let mut members: Vec<(String, u32)> = Vec::new();
    if let Some(ci) = abc.classes.get(cidx) {
        members.push(("cinit".to_owned(), ci.cinit));
    }
    if let Some(inst) = abc.instances.get(cidx) {
        members.push(("constructor".to_owned(), inst.iinit));
        for tr in &inst.traits {
            let (_, lname_s, _) = extract_qname_parts(abc, tr.name);
            let lname = lname_s.as_str();
            match tr.data {
                TraitData::Method { method, .. } => members.push((lname.to_owned(), method)),
                TraitData::Getter { method, .. } => members.push((format!("get:{lname}"), method)),
                TraitData::Setter { method, .. } => members.push((format!("set:{lname}"), method)),
                TraitData::Function { function, .. } => members.push((lname.to_owned(), function)),
                _ => {}
            }
        }
    }
    if let Some(ci) = abc.classes.get(cidx) {
        for tr in &ci.traits {
            let (_, lname_s, _) = extract_qname_parts(abc, tr.name);
            let lname = lname_s.as_str();
            match tr.data {
                TraitData::Method { method, .. } => members.push((lname.to_owned(), method)),
                TraitData::Getter { method, .. } => members.push((format!("get:{lname}"), method)),
                TraitData::Setter { method, .. } => members.push((format!("set:{lname}"), method)),
                TraitData::Function { function, .. } => members.push((lname.to_owned(), function)),
                _ => {}
            }
        }
    }

    let mut text = String::new();
    for (label, midx) in members {
        let Some((_, body)) = abc.body_for_method(midx) else {
            continue;
        };
        use std::fmt::Write as _;
        if !text.is_empty() {
            text.push('\n');
        }
        let _ = writeln!(&mut text, "// === #{label} ===");
        let bytes = body.code_bytes(&abc.backing_bytes);
        let instrs = decode_instructions(bytes)?;
        if format == CodeReadFormat::RawPcode {
            for ins in &instrs {
                let _ = writeln!(&mut text, "{:04}: {:?}", ins.offset, ins.op);
            }
        } else {
            let cfg = build_cfg(instrs, bytes.len() as u32, &body.exceptions);
            let _ = writeln!(&mut text, "{cfg:#?}");
        }
    }
    Ok(text)
}

fn build_as2_unit_outline(
    target: &As2Target,
    program: &afdec_avm1::As2Program,
    source: &str,
    bound_symbols: Vec<u16>,
    bytecode_bytes: u32,
    instruction_count: u32,
) -> CodeUnitOutline {
    let lines: Vec<&str> = source.lines().collect();
    let mut members = Vec::new();
    for item in &program.items {
        match item {
            As2Item::Class(c) => {
                let cname = c
                    .name
                    .iter()
                    .map(afdec_avm1::Ident::as_str)
                    .collect::<Vec<_>>()
                    .join(".");
                let sig = match &c.extends {
                    Some(ext) => {
                        let ext_s = ext
                            .iter()
                            .map(afdec_avm1::Ident::as_str)
                            .collect::<Vec<_>>()
                            .join(".");
                        format!("class {cname} extends {ext_s}")
                    }
                    None => format!("class {cname}"),
                };
                let needle = format!("class {cname}");
                let lspan = lines
                    .iter()
                    .position(|l| l.contains(&needle))
                    .map(|i| [(i as u32) + 1, (i as u32) + 1]);
                members.push(CodeOutlineMember {
                    kind: "class".to_owned(),
                    name: cname,
                    signature: sig,
                    is_static: false,
                    visibility: "public".to_owned(),
                    member_uri: None,
                    bytecode_bytes,
                    instruction_count,
                    line_span: lspan,
                });
            }
            As2Item::Interface(iface) => {
                let iname = iface
                    .name
                    .iter()
                    .map(afdec_avm1::Ident::as_str)
                    .collect::<Vec<_>>()
                    .join(".");
                let sig = format!("interface {iname}");
                let needle = format!("interface {iname}");
                let lspan = lines
                    .iter()
                    .position(|l| l.contains(&needle))
                    .map(|i| [(i as u32) + 1, (i as u32) + 1]);
                members.push(CodeOutlineMember {
                    kind: "interface".to_owned(),
                    name: iname,
                    signature: sig,
                    is_static: false,
                    visibility: "public".to_owned(),
                    member_uri: None,
                    bytecode_bytes: 0,
                    instruction_count: 0,
                    line_span: lspan,
                });
            }
            As2Item::EventHandler(_) => {
                let first_line = lines
                    .iter()
                    .find(|l| !l.trim().is_empty())
                    .map(|l| l.trim().trim_end_matches('{').trim().to_owned())
                    .unwrap_or_else(|| classify_as2_target_kind(target).to_owned());
                let total_l = (lines.len() as u32).max(1);
                members.push(CodeOutlineMember {
                    kind: "event_handler".to_owned(),
                    name: first_line.clone(),
                    signature: first_line,
                    is_static: false,
                    visibility: "public".to_owned(),
                    member_uri: None,
                    bytecode_bytes,
                    instruction_count,
                    line_span: Some([1, total_l]),
                });
            }
            As2Item::Stmt(afdec_avm1::Stmt::Function(f)) => {
                let fname = f
                    .name
                    .as_ref()
                    .map(|i| i.as_str().to_owned())
                    .unwrap_or_else(|| "<anonymous>".to_owned());
                let params: Vec<String> =
                    f.params.iter().map(|p| p.name.as_str().to_owned()).collect();
                let sig = format!("function {fname}({})", params.join(", "));
                let needle = format!("function {fname}(");
                let lspan = lines
                    .iter()
                    .position(|l| l.contains(&needle))
                    .map(|i| [(i as u32) + 1, (i as u32) + 1]);
                members.push(CodeOutlineMember {
                    kind: "function".to_owned(),
                    name: fname,
                    signature: sig,
                    is_static: false,
                    visibility: "public".to_owned(),
                    member_uri: None,
                    bytecode_bytes: 0,
                    instruction_count: 0,
                    line_span: lspan,
                });
            }
            As2Item::Stmt(_) => {}
        }
    }
    if members.is_empty() {
        let total_l = (lines.len() as u32).max(1);
        let kind_label = classify_as2_target_kind(target);
        members.push(CodeOutlineMember {
            kind: kind_label.to_owned(),
            name: "entry".to_owned(),
            signature: format!("{kind_label}()"),
            is_static: false,
            visibility: "public".to_owned(),
            member_uri: None,
            bytecode_bytes,
            instruction_count,
            line_span: Some([1, total_l]),
        });
    }
    CodeUnitOutline {
        unit_kind: classify_as2_target_kind(target).to_owned(),
        super_class: None,
        interfaces: Vec::new(),
        bound_symbols,
        members,
    }
}

fn collect_avm1_entry_reachable_pcs(cfg: &afdec_avm1::Avm1Cfg, entry_offset: u32) -> FxHashSet<u32> {
    let mut visited_blocks = FxHashSet::default();
    let mut reachable_pcs = FxHashSet::default();
    let Some(&start_bid) = cfg.offset_to_block.get(&entry_offset) else {
        return reachable_pcs;
    };
    let mut q = VecDeque::new();
    q.push_back(start_bid);
    while let Some(bid) = q.pop_front() {
        if !visited_blocks.insert(bid) {
            continue;
        }
        let Some(blk) = cfg.blocks.get(bid.0 as usize) else {
            continue;
        };
        for &pc in &blk.instr_offsets {
            reachable_pcs.insert(pc);
        }
        for &succ in &blk.succs {
            if !visited_blocks.contains(&succ) {
                q.push_back(succ);
            }
        }
    }
    reachable_pcs
}

fn suggest_as3_class_uris(movie: &MovieSnapshot, query_cls: &str) -> Vec<String> {
    let needle = query_cls.rsplit('.').next().unwrap_or(query_cls).to_ascii_lowercase();
    let mut scored: Vec<(usize, String)> = Vec::new();
    for abc in &movie.abcs {
        for cls in list_classes(abc) {
            let lower = cls.qname.to_ascii_lowercase();
            let short_lower = cls.name.to_ascii_lowercase();
            let dist = if lower.contains(&needle) {
                0
            } else {
                levenshtein_bounded(&needle, &short_lower, 4)
            };
            if dist <= 3 {
                scored.push((dist, CodeUri::as3(&movie.alias, &cls.qname, None).to_string()));
            }
        }
    }
    scored.sort();
    scored.dedup_by(|a, b| a.1 == b.1);
    scored.into_iter().take(5).map(|(_, u)| u).collect()
}

fn suggest_as3_member_uris(
    movie: &MovieSnapshot,
    class_name: &str,
    query_member: &str,
) -> Vec<String> {
    let Some((abc_idx, cidx)) = movie.find_as3_class(class_name) else {
        return suggest_as3_class_uris(movie, class_name);
    };
    let Some(fo) = inspect_class_outline_fast(&movie.abcs[abc_idx], cidx) else {
        return Vec::new();
    };
    let needle = query_member.to_ascii_lowercase();
    let mut scored: Vec<(usize, String)> = Vec::new();
    for m in &fo.members {
        let lower = m.name.to_ascii_lowercase();
        let dist = if lower.contains(&needle) {
            0
        } else {
            levenshtein_bounded(&needle, &lower, 4)
        };
        if dist <= 3 {
            let anchor = match m.ns_anchor {
                Some(ns) => format!("{}@ns{ns}", m.name),
                None => m.name.clone(),
            };
            scored.push((
                dist,
                CodeUri::as3(&movie.alias, class_name, Some(anchor)).to_string(),
            ));
        }
    }
    scored.sort();
    scored.dedup_by(|a, b| a.1 == b.1);
    scored.into_iter().take(5).map(|(_, u)| u).collect()
}

fn suggest_as2_unit_uris(movie: &MovieSnapshot, target: &As2Target) -> Vec<String> {
    let want_owner = as2_target_owner(target);
    let mut out: Vec<String> = movie
        .as2_units
        .iter()
        .filter(|u| as2_target_owner(&u.target) == want_owner)
        .take(5)
        .map(|u| u.uri.to_string())
        .collect();
    if out.is_empty() {
        out.extend(movie.as2_units.iter().take(5).map(|u| u.uri.to_string()));
    }
    out
}

fn levenshtein_bounded(a: &str, b: &str, max_dist: usize) -> usize {
    let ac: Vec<char> = a.chars().collect();
    let bc: Vec<char> = b.chars().collect();
    if ac.len().abs_diff(bc.len()) > max_dist {
        return max_dist + 1;
    }
    let mut prev: Vec<usize> = (0..=bc.len()).collect();
    let mut curr = vec![0usize; bc.len() + 1];
    for (i, &ca) in ac.iter().enumerate() {
        curr[0] = i + 1;
        let mut row_min = curr[0];
        for (j, &cb) in bc.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
            row_min = row_min.min(curr[j + 1]);
        }
        if row_min > max_dist {
            return max_dist + 1;
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[bc.len()]
}

fn as2_target_owner(target: &As2Target) -> CharacterId {
    match target {
        As2Target::RootFrameAction { .. } | As2Target::RootClipEvent { .. } => CharacterId::STAGE,
        As2Target::SymbolInit { symbol }
        | As2Target::SymbolFrameAction { symbol, .. }
        | As2Target::SymbolClipEvent { symbol, .. } => *symbol,
        As2Target::ButtonCond { button, .. } => *button,
    }
}

#[allow(dead_code)]
fn _keep_imports_used(
    _a: &SymbolTarget,
    _b: &SymbolSelector,
    _c: &ExternalUrlResolution,
    _d: &XrefExtractContext<'_>,
) {
}
