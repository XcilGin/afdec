//! Host workbench SWF preparation (`FAM_META` stripping + header/SHA-1 telemetry), standalone/live
//! runtime bundle export (`FamRT`, `FamCfg`, `FamPatch_N`, `rt.as`/`bridge.as`/`shot.as`), and native
//! AVM2 FDB method-entry `debugfile`/`debugline` instrumentation (`enable_fdb`).

use crate::builder::synthesize_empty_script;
use crate::error::AuthorError;
use crate::patch_compiler::PatchDomainEnv;
use afdec_avm1::{compile_as2_program, parse_as2_program, CompileOptions};
use afdec_avm2::codec::{emit_abc, extract_abcs_from_swf, write_abc_to_swf, AbcEmitOptions};
use afdec_avm2::compile::typecheck::check_compilation_unit;
use afdec_avm2::lift::extract_qname_parts;
use afdec_avm2::{
    compile_parsed_unit_with_options, decode_instructions, find_class_by_qname,
    parse_compilation_unit, verify_abc, AbcFileSnapshot, AbcWriter, Avm2CompileOptions, Avm2Op,
    ClassHierarchyProvider, MethodCodeStorage, MultinameInfo, NamespaceKind, RelocCode, RelocInstr,
    TraitData,
};
use afdec_core::{
    AbcId, AfdecUri, As2Target, ByteSpan, CharacterId, MovieId, TagSlotId, VerifyReport,
};
use afdec_graph::{VmKind, WorkspaceGraph};
use afdec_swf::tag::{
    AssetExport, DefineBinaryDataTag, DefineSpriteTag, DoAbc2Tag, EnableDebugger2Tag,
    PlaceObject2Tag, SymbolClassTag,
};
use afdec_swf::{
    emit_swf, parse_swf, tag_code, Compression, EmitOptions, HeaderEncoding, PayloadSlice,
    SwfContainer, SwfString, TagPayload, TagSlot, TypedTag,
};
use rustc_hash::{FxHashMap, FxHashSet};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::fs;
use std::path::Path;
use std::sync::Arc;

/// Private SWF tag code storing FlashAIMaster patch & surgery metadata inside saved `.mod.swf` files.
pub const FAM_META_TAG_CODE: u16 = 1001;

/// Prefix prepended to every AVM2 `debugfile` label for FDB module discovery.
pub const FDB_LABEL_PREFIX: &str = "fam|";

/// Standard MD5-crypt password hash placed in `EnableDebugger2` (tag 64).
const ENABLE_DEBUGGER2_MD5: &str = "$1$ax$gpOXwATymsB.3D70u13r41";

const AS3_PATCH_IMPORTS: &str = "import flash.display.*; import flash.events.*; import flash.geom.*; import flash.text.*; import flash.utils.*; import flash.ui.*; import flash.net.*; import flash.system.*; import flash.filters.*; import flash.media.*;";

/// Input request for [`prepare_host_swf`].
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct HostPrepareSwfRequest {
    pub input_path: String,
    /// Destination path written only when `input_path` contained a `FAM_META (1001)` block that was stripped.
    #[serde(default)]
    pub clean_out_path: Option<String>,
}

/// Output telemetry and stripped metadata from [`prepare_host_swf`].
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct HostPrepareSwfOutput {
    /// Path to the clean base SWF (`clean_out_path` when `stripped_fam_meta == true`, otherwise `input_path`).
    pub clean_swf_path: String,
    pub stripped_fam_meta: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fam_meta: Option<Value>,
    pub is_as3: bool,
    pub swf_version: u8,
    pub frame_count: u16,
    pub fps: f64,
    pub stage_width_px: i32,
    pub stage_height_px: i32,
    pub background_rgb: u32,
    pub script_bytes: u64,
    /// Lowercase hex SHA-1 of the uncompressed `FWS` representation (compatible with `.famcache` keys).
    pub fws_sha1: String,
}

/// Single startup hook patch compiled into the exported SWF (`FamPatch_N` in AVM2, `DoAction` in AVM1).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct HostStartupPatch {
    pub title: String,
    pub code: String,
}

/// Request for [`export_host_bundle`].
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct HostExportBundleRequest {
    #[serde(default)]
    pub movie_alias: Option<String>,
    pub out_path: String,
    /// `true` when building the temporary `~fam_<game>.swf` launched in Flash Player with the live socket bridge.
    #[serde(default)]
    pub live: bool,
    /// Local TCP port of the Java workbench bridge (`FamCfg.port` / `__FAM_PORT__`).
    #[serde(default)]
    pub bridge_port: Option<u16>,
    /// When `true` (AVM2 + `live`), marks every method body with `debugfile "fam|<label>"` + `debugline 1` and injects `EnableDebugger2`.
    #[serde(default)]
    pub enable_fdb: bool,
    /// When `true`, compresses the output SWF with Zlib (`CWS`); when `false`, writes `FWS` for instant local player startup.
    #[serde(default)]
    pub compress: bool,
    /// Runtime bridge source (`FamRT.as` for AVM2, or assembled `rt.as [+ bridge.as + shot.as]` for AVM1).
    #[serde(default)]
    pub rt_source: Option<String>,
    /// Enabled persistent runtime hook patches (`Patch.Kind == HOOK`).
    #[serde(default)]
    pub startup_patches: Vec<HostStartupPatch>,
    /// Optional extra JSON fields (`surgeries`, `recipe`, etc.) merged into `FAM_META` when saving `.mod.swf`.
    #[serde(default)]
    pub fam_meta_extra: Option<Value>,
}

/// Output statistics from [`export_host_bundle`].
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct HostExportBundleOutput {
    pub out_path: String,
    pub bytes_written: usize,
    pub generated_tags: usize,
    pub fdb_marked_bodies: usize,
    pub dirty_tags_reencoded: usize,
    pub untouched_tags_verbatim: usize,
}

/// Strips any previously embedded `FAM_META (1001)` tag, its trailing generated runtime/patch
/// tags (`tags` count), and hoisted `DoABC2("fam" | "famcfg")` tags from `container`.
/// Returns `(stripped_fam_meta, parsed_fam_meta)`.
pub(crate) fn strip_fam_bundle_tags(container: &mut SwfContainer) -> (bool, Option<Value>) {
    let Some(meta_idx) = container
        .tags
        .iter()
        .position(|t| t.code == FAM_META_TAG_CODE)
    else {
        return (false, None);
    };

    let meta_bytes = tag_raw_body(&container.tags[meta_idx], container.raw.as_slice());
    let mut gen_count = 0usize;
    let mut fam_meta: Option<Value> = None;
    if let Ok(parsed_val) = serde_json::from_slice::<Value>(meta_bytes) {
        gen_count = parsed_val
            .get("tags")
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize;
        fam_meta = Some(parsed_val);
    }
    // Never remove the final `End (0)` tag even if `tags` count was corrupted.
    let max_removable_end = container
        .tags
        .len()
        .saturating_sub(usize::from(
            container
                .tags
                .last()
                .is_some_and(|t| t.code == tag_code::END),
        ));
    let remove_end = (meta_idx + 1 + gen_count).min(max_removable_end);
    if remove_end > meta_idx {
        container.tags.drain(meta_idx..remove_end);
    }
    container.tags.retain(|slot| {
        if let TagPayload::Parsed(ref typed) = slot.payload {
            if let TypedTag::DoAbc2(ref d) = **typed {
                if matches!(d.name.as_str(), "fam" | "famcfg") {
                    return false;
                }
            }
        }
        true
    });
    (true, fam_meta)
}

/// Inspects a host `.swf` file, strips any previously embedded `FAM_META (1001)` + generated runtime
/// tags when reopening a saved `.mod.swf`, and computes exact header + `FWS` SHA-1 telemetry.
pub fn prepare_host_swf(req: &HostPrepareSwfRequest) -> Result<HostPrepareSwfOutput, AuthorError> {
    let input_path = Path::new(&req.input_path);
    let raw = fs::read(input_path).map_err(|e| AuthorError::Io {
        path: req.input_path.clone(),
        detail: e.to_string(),
    })?;
    let mut container = parse_swf(&raw)?;

    let (stripped_fam_meta, fam_meta) = strip_fam_bundle_tags(&mut container);

    let is_as3 = is_container_as3(&container);
    let swf_version = container.header.version;
    let frame_count = container.header.frame_count;
    let fps = container.header.fps();
    let rect = container.header.frame_size;
    let stage_width_px = ((rect.x_max.0 - rect.x_min.0) / 20).max(1);
    let stage_height_px = ((rect.y_max.0 - rect.y_min.0) / 20).max(1);
    let background_rgb = container_background_rgb(&container);
    let script_bytes = estimate_container_script_bytes(&container);

    let (fws_bytes, _) = emit_swf(
        &container,
        &EmitOptions {
            target_compression: Some(Compression::None),
            preserve_trailing_bytes: true,
            ..EmitOptions::default()
        },
    )?;
    let fws_sha1 = sha1_hex(&fws_bytes);

    let clean_swf_path = if stripped_fam_meta {
        if let Some(ref out_p) = req.clean_out_path {
            crate::output::write_atomic(Path::new(out_p), &fws_bytes).map_err(|e| {
                AuthorError::Io {
                    path: out_p.clone(),
                    detail: e.to_string(),
                }
            })?;
            out_p.clone()
        } else {
            req.input_path.clone()
        }
    } else {
        req.input_path.clone()
    };

    Ok(HostPrepareSwfOutput {
        clean_swf_path,
        stripped_fam_meta,
        fam_meta,
        is_as3,
        swf_version,
        frame_count,
        fps: f64::from(fps),
        stage_width_px,
        stage_height_px,
        background_rgb,
        script_bytes,
        fws_sha1,
    })
}

/// Exports the resident `WorkspaceGraph` movie at its current snapshot into either:
/// 1. A pure zero-ripple standalone `.swf` (with optional zero-overhead `FAM_META` surgery manifest when saving `.mod.swf` without runtime hooks),
/// 2. A standalone `.mod.swf` bundling surgical edits + `FamRT`/`rt.as` + `FamPatch_1..N` startup hooks, or
/// 3. A live workbench `~fam_<game>.swf` with `FamRT` + `FamCfg(port)` + optional AVM2 FDB method-entry markers (`enable_fdb`).
pub fn export_host_bundle(
    ws: &WorkspaceGraph,
    req: &HostExportBundleRequest,
) -> Result<HostExportBundleOutput, AuthorError> {
    let movie_id: MovieId = match req.movie_alias.as_deref() {
        Some(alias) => ws.movie_id_by_alias(alias)?,
        None => ws.movie_order.first().copied().ok_or_else(|| {
            AuthorError::InvalidSpec("workspace contains no mounted SWF movies".to_owned())
        })?,
    };
    let movie = ws
        .movies
        .get(&movie_id)
        .ok_or_else(|| AuthorError::InvalidSpec("target movie not found in workspace".to_owned()))?;

    let mut container = movie.container.clone();
    let is_as3 = movie.vm != VmKind::Avm1;
    let swf_version = container.header.version;

    let mut used_fdb_labels: FxHashSet<String> = FxHashSet::default();
    let mut fdb_marked_bodies = 0usize;

    // Step 1: Optional AVM2 FDB method-entry marking (`debugfile "fam|<label>"` + `debugline 1`)
    if is_as3 && req.live && req.enable_fdb {
        // Replace any pre-existing EnableDebugger / DebugID / EnableDebugger2 tags with our EnableDebugger2
        container
            .tags
            .retain(|t| !matches!(t.code, tag_code::ENABLE_DEBUGGER | 63 | tag_code::ENABLE_DEBUGGER2));
        let insert_at = container
            .tags
            .iter()
            .position(|t| t.code == tag_code::FILE_ATTRIBUTES)
            .map(|idx| idx + 1)
            .unwrap_or(0);
        let next_slot = alloc_tag_slot_id(&container);
        container.tags.insert(
            insert_at,
            TagSlot::new_parsed(
                next_slot,
                TypedTag::EnableDebugger2(EnableDebugger2Tag {
                    reserved: 0,
                    password_md5: SwfString::from_utf8(ENABLE_DEBUGGER2_MD5),
                }),
            ),
        );

        for orig_abc in &movie.abcs {
            let mut marked_abc = orig_abc.clone();
            let marked = mark_abc_method_entries(&mut marked_abc, &mut used_fdb_labels)?;
            if marked > 0 {
                write_abc_to_swf(
                    &mut container,
                    &marked_abc,
                    &AbcEmitOptions {
                        compact_pools: false,
                    },
                )?;
                fdb_marked_bodies += marked;
            }
        }

        instrument_embedded_fambin_swfs(
            &mut container,
            &mut used_fdb_labels,
            &mut fdb_marked_bodies,
        )?;
    }

    let need_runtime = req.live || !req.startup_patches.is_empty();
    let mut head_gen_tags: Vec<TagSlot> = Vec::new();
    let mut gen_tags: Vec<TagSlot> = Vec::new();
    let mut next_slot_num = alloc_tag_slot_id(&container).0;
    let mut next_slot = || {
        let id = TagSlotId(next_slot_num);
        next_slot_num = next_slot_num.saturating_add(1);
        id
    };

    let mut hooks_meta: Vec<Value> = Vec::with_capacity(req.startup_patches.len());

    if need_runtime {
        let rt_src = req
            .rt_source
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| {
                AuthorError::InvalidSpec(
                    "rt_source is required when live=true or startup_patches is non-empty"
                        .to_owned(),
                )
            })?;

        if is_as3 {
            let domain_env = PatchDomainEnv::new(Some(ws.app_domains.as_ref()), Some(movie_id));
            let builtin_only_env = PatchDomainEnv::new(None, None);

            let host_char_id_num = max_character_id(&container).saturating_add(1);
            if host_char_id_num == 0 || host_char_id_num == u16::MAX {
                return Err(AuthorError::InvalidSpec(
                    "movie has no free CharacterId for FamRT host sprite".to_owned(),
                ));
            }
            let host_char_id = CharacterId(host_char_id_num);
            let host_depth = free_root_depth(&container);

            // Compile FamRT.as (mark for FDB if enabled so `FamRT.dbgProbe` is registered)
            let mut fam_rt_abc = compile_single_as3_abc("fam", rt_src, &builtin_only_env)?;
            if req.live && req.enable_fdb {
                let rt_marked = mark_abc_method_entries(&mut fam_rt_abc, &mut used_fdb_labels)?;
                fdb_marked_bodies += rt_marked;
            }
            let (fam_rt_bytes, _) = emit_abc(&fam_rt_abc, &AbcEmitOptions { compact_pools: true })?;

            // Hoist DoABC2("fam", FamRT) and optional DoABC2("famcfg", FamCfg) to head_end_index
            // (after EnableDebugger2, before all game DoAbc/DoAbc2 tags) so FDB sees FamRT.dbgProbe
            // before the first eager game script break.
            head_gen_tags.push(make_lazy_do_abc2(next_slot(), "fam", fam_rt_bytes));

            if req.live {
                let port = req.bridge_port.unwrap_or(0);
                let cfg_src =
                    format!("package {{ public class FamCfg {{ public static var port:int = {port}; }} }}\n");
                let cfg_abc = compile_single_as3_abc("famcfg", &cfg_src, &builtin_only_env)?;
                let (cfg_bytes, _) = emit_abc(&cfg_abc, &AbcEmitOptions { compact_pools: true })?;
                head_gen_tags.push(make_lazy_do_abc2(next_slot(), "famcfg", cfg_bytes));
            }

            // 1. Empty nameless 1-frame DefineSprite (nameless avoids #1056 on sealed Document Classes)
            gen_tags.push(TagSlot::new_parsed(
                next_slot(),
                TypedTag::DefineSprite(DefineSpriteTag {
                    id: host_char_id,
                    frame_count: 1,
                    sub_tags: vec![
                        TagSlot::new_parsed(TagSlotId(1), TypedTag::ShowFrame),
                        TagSlot::new_parsed(TagSlotId(2), TypedTag::End),
                    ],
                    sub_tags_dirty: true,
                    trailing_bytes: None,
                }),
            ));

            // 2. Startup hook patches `FamPatch_1..N` linked against `WorkspaceGraph` domain
            for (idx0, patch) in req.startup_patches.iter().enumerate() {
                let n = idx0 + 1;
                let cls_name = format!("FamPatch_{n}");
                let abc_label = format!("famp{n}");
                let wrapped = wrap_as3_patch_class(&cls_name, &patch.code);
                let patch_abc =
                    compile_single_as3_abc(&abc_label, &wrapped, &domain_env).map_err(|e| {
                        AuthorError::InvalidSpec(format!(
                            "patch \"{}\": {}",
                            patch.title,
                            remap_wrapped_error_line(&e.to_string(), 2)
                        ))
                    })?;
                let (patch_bytes, _) =
                    emit_abc(&patch_abc, &AbcEmitOptions { compact_pools: true })?;
                gen_tags.push(make_lazy_do_abc2(next_slot(), &abc_label, patch_bytes));
                hooks_meta.push(json!({
                    "title": patch.title,
                    "code": patch.code,
                }));
            }

            // 3. SymbolClass(host_char_id -> "FamRT") + PlaceObject2(depth, host_char_id)
            gen_tags.push(TagSlot::new_parsed(
                next_slot(),
                TypedTag::SymbolClass(SymbolClassTag {
                    symbols: vec![AssetExport {
                        id: host_char_id,
                        name: SwfString::from_utf8("FamRT"),
                    }],
                }),
            ));
            gen_tags.push(TagSlot::new_parsed(
                next_slot(),
                TypedTag::PlaceObject2(PlaceObject2Tag {
                    is_move: false,
                    depth: host_depth,
                    character_id: Some(host_char_id),
                    matrix: None,
                    color_transform: None,
                    ratio: None,
                    name: None,
                    clip_depth: None,
                    clip_actions: None,
                }),
            ));
        } else {
            // AVM1 runtime + startup hook DoActions
            let rt_bytes = compile_as2_actions(rt_src, swf_version, "fam_rt")?;
            gen_tags.push(TagSlot::new_parsed(
                next_slot(),
                TypedTag::DoAction(PayloadSlice::from_owned(rt_bytes)),
            ));

            for (idx0, patch) in req.startup_patches.iter().enumerate() {
                let n = idx0 + 1;
                let wrapped = wrap_as2_startup_patch(n, &patch.code);
                let act_bytes = compile_as2_actions(&wrapped, swf_version, &format!("famp{n}"))
                    .map_err(|e| {
                        AuthorError::InvalidSpec(format!(
                            "patch \"{}\": {}",
                            patch.title,
                            remap_wrapped_error_line(&e.to_string(), 3)
                        ))
                    })?;
                gen_tags.push(TagSlot::new_parsed(
                    next_slot(),
                    TypedTag::DoAction(PayloadSlice::from_owned(act_bytes)),
                ));
                hooks_meta.push(json!({
                    "title": patch.title,
                    "code": patch.code,
                }));
            }
        }
    }

    let head_gen_count = head_gen_tags.len();
    let frame_gen_count = gen_tags.len();
    let total_generated_tags = head_gen_count + frame_gen_count;

    if !head_gen_tags.is_empty() {
        let head_pos = head_end_index(&container);
        container.tags.splice(head_pos..head_pos, head_gen_tags);
    }

    // Emit FAM_META (1001) whenever runtime tags were generated OR caller supplied surgery metadata
    let should_write_meta = total_generated_tags > 0 || req.fam_meta_extra.is_some();
    if should_write_meta {
        let mut meta_obj = serde_json::Map::new();
        meta_obj.insert("v".to_owned(), json!(2));
        meta_obj.insert("app".to_owned(), json!("FlashAIMaster"));
        meta_obj.insert("tags".to_owned(), json!(frame_gen_count));
        if head_gen_count > 0 {
            meta_obj.insert("head_tags".to_owned(), json!(head_gen_count));
        }
        meta_obj.insert("patches".to_owned(), Value::Array(hooks_meta));
        if let Some(Value::Object(extra_map)) = &req.fam_meta_extra {
            for (k, v) in extra_map {
                if !matches!(k.as_str(), "v" | "app" | "tags" | "head_tags" | "patches") {
                    meta_obj.insert(k.clone(), v.clone());
                }
            }
        }
        let meta_bytes = serde_json::to_vec(&Value::Object(meta_obj))
            .map_err(|e| AuthorError::InvalidSpec(e.to_string()))?;
        let meta_slot = TagSlot::new_opaque(
            next_slot(),
            FAM_META_TAG_CODE,
            meta_bytes,
            HeaderEncoding::ForcedLong,
        );

        let splice_pos = if is_as3 {
            first_show_frame_index(&container)
        } else {
            head_end_index(&container)
        };
        let mut to_insert = Vec::with_capacity(1 + gen_tags.len());
        to_insert.push(meta_slot);
        to_insert.extend(gen_tags);
        container.tags.splice(splice_pos..splice_pos, to_insert);
    }

    let target_comp = if req.compress {
        Compression::Zlib
    } else {
        Compression::None
    };
    let (out_bytes, emit_stats) = emit_swf(
        &container,
        &EmitOptions {
            target_compression: Some(target_comp),
            preserve_trailing_bytes: true,
            ..EmitOptions::default()
        },
    )?;

    let out_path = Path::new(&req.out_path);
    crate::output::write_atomic(out_path, &out_bytes).map_err(|e| AuthorError::Io {
        path: req.out_path.clone(),
        detail: e.to_string(),
    })?;

    Ok(HostExportBundleOutput {
        out_path: req.out_path.clone(),
        bytes_written: out_bytes.len(),
        generated_tags: total_generated_tags,
        fdb_marked_bodies,
        dirty_tags_reencoded: emit_stats.dirty_tags_reencoded,
        untouched_tags_verbatim: emit_stats.untouched_tags_verbatim,
    })
}

fn extract_nonneg_usize(abc: &AbcFileSnapshot, op: &Avm2Op) -> Option<usize> {
    match op {
        Avm2Op::PushByte(b) if *b >= 0 => Some(*b as usize),
        Avm2Op::PushShort(v) if *v >= 0 => Some(*v as usize),
        Avm2Op::PushInt(idx) => abc
            .cpool
            .get_int(*idx)
            .ok()
            .and_then(|v| usize::try_from(v).ok()),
        Avm2Op::PushUint(idx) => abc.cpool.get_uint(*idx).ok().map(|v| v as usize),
        Avm2Op::PushDouble(idx) => abc.cpool.get_double(*idx).ok().and_then(|d| {
            if d >= 0.0 && d.fract() == 0.0 && d <= (usize::MAX as f64) {
                Some(d as usize)
            } else {
                None
            }
        }),
        _ => None,
    }
}

fn make_usize_push_op(
    pool: &mut afdec_avm2::ConstantPool,
    val: usize,
) -> Result<Avm2Op, AuthorError> {
    if val <= 127 {
        Ok(Avm2Op::PushByte(val as i8))
    } else if val <= 16_383 {
        Ok(Avm2Op::PushShort(val as i32))
    } else if let Ok(v) = i32::try_from(val) {
        Ok(Avm2Op::PushInt(pool.intern_int(v)?))
    } else if let Ok(v) = u32::try_from(val) {
        Ok(Avm2Op::PushUint(pool.intern_uint(v)?))
    } else {
        Ok(Avm2Op::PushDouble(pool.intern_double(val as f64)?))
    }
}

fn instrument_embedded_fambin_swfs(
    container: &mut SwfContainer,
    used_labels: &mut FxHashSet<String>,
    fdb_marked_bodies: &mut usize,
) -> Result<(), AuthorError> {
    let mut bin_id: Option<CharacterId> = None;
    for slot in &container.tags {
        if let TagPayload::Parsed(ref typed) = slot.payload {
            if let TypedTag::SymbolClass(ref sc) = **typed {
                if let Some(sym) = sc.symbols.iter().find(|s| s.name.as_str() == "FamBin") {
                    bin_id = Some(sym.id);
                    break;
                }
            }
        }
    }
    let Some(bin_id) = bin_id else {
        return Ok(());
    };

    let mut bin_tag_idx: Option<(usize, TagSlotId)> = None;
    let mut old_blob: Vec<u8> = Vec::new();
    for (idx, slot) in container.tags.iter().enumerate() {
        if let TagPayload::Parsed(ref typed) = slot.payload {
            if let TypedTag::DefineBinaryData(ref bd) = **typed {
                if bd.id == bin_id {
                    bin_tag_idx = Some((idx, slot.slot_id));
                    old_blob = bd.data.as_slice(container.raw.as_slice()).to_vec();
                    break;
                }
            }
        }
    }
    let Some((bin_tag_idx, bin_slot_id)) = bin_tag_idx else {
        return Ok(());
    };
    if old_blob.is_empty() {
        return Ok(());
    }

    let abcs = extract_abcs_from_swf(container)?;
    let Some((mut famdata_abc, cidx)) = abcs.into_iter().find_map(|abc| {
        let cidx = find_class_by_qname(&abc, "FamData")?;
        Some((abc, cidx))
    }) else {
        return Ok(());
    };

    let Some(init_midx) = famdata_abc.classes[cidx].traits.iter().find_map(|tr| {
        if simple_multiname(&famdata_abc, tr.name) == "init" {
            if let TraitData::Method { method, .. } = tr.data {
                return Some(method);
            }
        }
        None
    }) else {
        return Ok(());
    };

    let Some(body_idx) = famdata_abc
        .bodies
        .iter()
        .position(|b| b.method_idx == init_midx)
    else {
        return Ok(());
    };

    let orig_body = Arc::clone(&famdata_abc.bodies[body_idx]);
    let raw_code = orig_body.code_bytes(&famdata_abc.backing_bytes);
    let decoded = decode_instructions(raw_code)?;

    let mut ranges: Vec<(usize, usize)> = Vec::new();
    for k in 2..decoded.len() {
        if matches!(decoded[k].op, Avm2Op::NewArray(2 | 3)) {
            if let (Some(off), Some(len)) = (
                extract_nonneg_usize(&famdata_abc, &decoded[k - 2].op),
                extract_nonneg_usize(&famdata_abc, &decoded[k - 1].op),
            ) {
                match off.checked_add(len) {
                    Some(end) if end <= old_blob.len() => ranges.push((off, len)),
                    _ => return Ok(()),
                }
            }
        }
    }
    if ranges.is_empty() {
        return Ok(());
    }
    ranges.sort_unstable();
    ranges.dedup();

    let mut prev_end = 0usize;
    for &(off, len) in &ranges {
        if off < prev_end {
            return Ok(());
        }
        prev_end = off + len;
    }

    let mut new_blob: Vec<u8> = Vec::with_capacity(old_blob.len());
    let mut remap: FxHashMap<(usize, usize), (usize, usize)> = FxHashMap::default();
    let mut cursor = 0usize;
    let mut any_changed = false;

    for &(old_off, old_len) in &ranges {
        if old_off > cursor {
            new_blob.extend_from_slice(&old_blob[cursor..old_off]);
        }
        let slice = &old_blob[old_off..old_off + old_len];
        let new_off = new_blob.len();

        let mut handled_as3 = false;
        if slice.len() >= 3 && matches!(&slice[..3], b"FWS" | b"CWS" | b"ZWS") {
            if let Ok(mut child) = parse_swf(slice) {
                if is_container_as3(&child) {
                    child.tags.retain(|t| {
                        !matches!(
                            t.code,
                            tag_code::ENABLE_DEBUGGER | 63 | tag_code::ENABLE_DEBUGGER2
                        )
                    });
                    let insert_at = child
                        .tags
                        .iter()
                        .position(|t| t.code == tag_code::FILE_ATTRIBUTES)
                        .map(|i| i + 1)
                        .unwrap_or(0);
                    let dbg_slot = alloc_tag_slot_id(&child);
                    child.tags.insert(
                        insert_at,
                        TagSlot::new_parsed(
                            dbg_slot,
                            TypedTag::EnableDebugger2(EnableDebugger2Tag {
                                reserved: 0,
                                password_md5: SwfString::from_utf8(ENABLE_DEBUGGER2_MD5),
                            }),
                        ),
                    );
                    let mut child_abcs = extract_abcs_from_swf(&child)?;
                    for cabc in &mut child_abcs {
                        let m = mark_abc_method_entries(cabc, used_labels)?;
                        if m > 0 {
                            write_abc_to_swf(
                                &mut child,
                                cabc,
                                &AbcEmitOptions {
                                    compact_pools: false,
                                },
                            )?;
                            *fdb_marked_bodies += m;
                        }
                    }
                    let (emitted, _) = emit_swf(
                        &child,
                        &EmitOptions {
                            target_compression: Some(Compression::None),
                            preserve_trailing_bytes: true,
                            ..EmitOptions::default()
                        },
                    )?;
                    let new_len = emitted.len();
                    new_blob.extend_from_slice(&emitted);
                    remap.insert((old_off, old_len), (new_off, new_len));
                    any_changed = true;
                    handled_as3 = true;
                }
            }
        }
        if !handled_as3 {
            new_blob.extend_from_slice(slice);
            remap.insert((old_off, old_len), (new_off, old_len));
        }
        cursor = old_off + old_len;
    }
    if cursor < old_blob.len() {
        new_blob.extend_from_slice(&old_blob[cursor..]);
    }
    if !any_changed {
        return Ok(());
    }

    let mut reloc =
        RelocCode::from_decoded(&decoded, raw_code.len() as u32, &orig_body.exceptions);
    for k in 2..reloc.instrs.len() {
        let is_pair_array = matches!(
            reloc.instrs[k],
            RelocInstr::Op(Avm2Op::NewArray(2 | 3))
        );
        if !is_pair_array {
            continue;
        }
        let (off_opt, len_opt) = match (&reloc.instrs[k - 2], &reloc.instrs[k - 1]) {
            (RelocInstr::Op(op_off), RelocInstr::Op(op_len)) => (
                extract_nonneg_usize(&famdata_abc, op_off),
                extract_nonneg_usize(&famdata_abc, op_len),
            ),
            _ => (None, None),
        };
        if let (Some(old_off), Some(old_len)) = (off_opt, len_opt) {
            if let Some(&(new_off, new_len)) = remap.get(&(old_off, old_len)) {
                let pool = Arc::make_mut(&mut famdata_abc.cpool);
                let new_off_op = make_usize_push_op(pool, new_off)?;
                let new_len_op = make_usize_push_op(pool, new_len)?;
                reloc.instrs[k - 2] = RelocInstr::Op(new_off_op);
                reloc.instrs[k - 1] = RelocInstr::Op(new_len_op);
            }
        }
    }

    let (new_code, new_excs) = reloc.encode()?;
    let mut updated_body = (*orig_body).clone();
    updated_body.code = MethodCodeStorage::Compiled(Arc::from(new_code));
    updated_body.exceptions = new_excs;
    updated_body.dirty = true;
    famdata_abc.bodies[body_idx] = Arc::new(updated_body);

    write_abc_to_swf(
        container,
        &famdata_abc,
        &AbcEmitOptions {
            compact_pools: false,
        },
    )?;
    container.tags[bin_tag_idx] = TagSlot::new_parsed(
        bin_slot_id,
        TypedTag::DefineBinaryData(DefineBinaryDataTag {
            id: bin_id,
            reserved: 0,
            data: PayloadSlice::from_owned(new_blob),
        }),
    );
    Ok(())
}

/// Prepends `[debugfile "fam|<unique_label>", debugline 1]` at offset `0` of every method body
/// in `abc` and shifts `ExceptionInfo` absolute offsets by the prefix byte length.
pub fn mark_abc_method_entries(
    abc: &mut AbcFileSnapshot,
    used_labels: &mut FxHashSet<String>,
) -> Result<usize, AuthorError> {
    let method_labels = collect_abc_method_labels(abc);
    let mut marked = 0usize;

    for idx in 0..abc.bodies.len() {
        let orig_arc = Arc::clone(&abc.bodies[idx]);
        let base_label = method_labels
            .get(&orig_arc.method_idx)
            .cloned()
            .unwrap_or_else(|| format!("function#{}", orig_arc.method_idx));
        let mut unique = base_label.clone();
        let mut k = 2usize;
        while !used_labels.insert(unique.clone()) {
            unique = format!("{base_label} #{k}");
            k += 1;
        }

        let str_idx = Arc::make_mut(&mut abc.cpool)
            .intern_string_str(&format!("{FDB_LABEL_PREFIX}{unique}"))?;
        let orig_code = orig_arc.code_bytes(&abc.backing_bytes);
        let mut prefix_writer = AbcWriter::with_capacity(8);
        prefix_writer.write_u8(0xF1); // debugfile
        prefix_writer.write_u30(str_idx)?;
        prefix_writer.write_u8(0xF0); // debugline
        prefix_writer.write_u30(1)?;
        let mut full_code = prefix_writer.into_bytes();
        let shift = full_code.len() as u32;
        full_code.extend_from_slice(orig_code);

        let mut updated = (*orig_arc).clone();
        updated.code = MethodCodeStorage::Compiled(Arc::from(full_code));
        updated.dirty = true;
        for exc in &mut updated.exceptions {
            exc.from = exc.from.saturating_add(shift);
            exc.to = exc.to.saturating_add(shift);
            exc.target = exc.target.saturating_add(shift);
        }
        abc.bodies[idx] = Arc::new(updated);
        marked += 1;
    }

    Ok(marked)
}

fn collect_abc_method_labels(abc: &AbcFileSnapshot) -> FxHashMap<u32, String> {
    let mut map = FxHashMap::default();
    for (i, inst) in abc.instances.iter().enumerate() {
        let cls = package_qualified_name(abc, inst.name);
        map.entry(inst.iinit)
            .or_insert_with(|| format!("{cls}.constructor"));
        collect_trait_method_labels(abc, &inst.traits, Some(&cls), &mut map);
        if let Some(ci) = abc.classes.get(i) {
            map.entry(ci.cinit)
                .or_insert_with(|| format!("{cls}.static init"));
            collect_trait_method_labels(abc, &ci.traits, Some(&cls), &mut map);
        }
    }
    for (s, si) in abc.scripts.iter().enumerate() {
        map.entry(si.init)
            .or_insert_with(|| format!("script {s} init"));
        collect_trait_method_labels(abc, &si.traits, None, &mut map);
    }
    map
}

fn collect_trait_method_labels(
    abc: &AbcFileSnapshot,
    traits: &[afdec_avm2::TraitInfo],
    owner: Option<&str>,
    map: &mut FxHashMap<u32, String>,
) {
    for tr in traits {
        let (mi, prefix) = match tr.data {
            TraitData::Method { method, .. } => (method, ""),
            TraitData::Getter { method, .. } => (method, "get "),
            TraitData::Setter { method, .. } => (method, "set "),
            TraitData::Function { function, .. } => (function, ""),
            _ => continue,
        };
        let label = match owner {
            Some(cls) => format!("{cls}.{prefix}{}", simple_multiname(abc, tr.name)),
            None => package_qualified_name(abc, tr.name),
        };
        map.entry(mi).or_insert(label);
    }
}

fn simple_multiname(abc: &AbcFileSnapshot, mn_idx: u32) -> String {
    let (_, lname, _) = extract_qname_parts(abc, mn_idx);
    if lname.is_empty() {
        "?".to_owned()
    } else {
        lname.as_str().to_owned()
    }
}

fn package_qualified_name(abc: &AbcFileSnapshot, mn_idx: u32) -> String {
    let simple = simple_multiname(abc, mn_idx);
    if let Ok(Some(MultinameInfo::QName { ns, .. } | MultinameInfo::QNameA { ns, .. })) =
        abc.cpool.get_multiname(mn_idx)
    {
        if let Ok(Some(ns_info)) = abc.cpool.get_namespace(*ns) {
            if matches!(
                ns_info.kind,
                NamespaceKind::PackageNamespace | NamespaceKind::PackageInternalNs
            ) {
                if let Ok(Some(pkg)) = abc.cpool.get_string(ns_info.name) {
                    if !pkg.as_str().is_empty() {
                        return format!("{}.{simple}", pkg.as_str());
                    }
                }
            }
        }
    }
    simple
}

pub(crate) fn compile_single_as3_abc(
    abc_name: &str,
    source: &str,
    domain_env: &dyn ClassHierarchyProvider,
) -> Result<AbcFileSnapshot, AuthorError> {
    let mut abc = AbcFileSnapshot::new_empty(AbcId(0), TagSlotId(1), abc_name);
    let unit = parse_compilation_unit(source)?;
    compile_parsed_unit_with_options(
        &mut abc,
        &unit,
        Some(domain_env),
        abc_name,
        Avm2CompileOptions::default(),
    )?;
    let pkg_uri = unit
        .package
        .name
        .as_ref()
        .map(|s| s.as_str().to_owned())
        .unwrap_or_default();
    check_compilation_unit(&abc, &unit, &pkg_uri, Some(domain_env), 0)?;
    if abc.scripts.is_empty() {
        synthesize_empty_script(&mut abc, abc_name)?;
    }
    let rep: VerifyReport = verify_abc(&abc, Some(domain_env), abc_name);
    if !rep.ok {
        return Err(AuthorError::VerificationFailed { report: rep });
    }
    Ok(abc)
}

pub(crate) fn compile_as2_actions(
    source: &str,
    swf_version: u8,
    unit_name: &str,
) -> Result<Vec<u8>, AuthorError> {
    let ver = swf_version.max(6);
    let prog = parse_as2_program(source)?;
    let uri = AfdecUri::as2(
        unit_name,
        As2Target::RootFrameAction {
            frame: 1,
            action_index: 0,
        },
    );
    let compiled = compile_as2_program(
        &prog,
        CompileOptions {
            swf_version: ver,
            use_constant_pool: ver >= 5,
            deobfuscate: false,
        },
        &uri,
    )?;
    if !compiled.verify_report.ok {
        return Err(AuthorError::VerificationFailed {
            report: compiled.verify_report,
        });
    }
    Ok(compiled.bytes)
}

pub(crate) fn make_lazy_do_abc2(slot_id: TagSlotId, name: &str, abc_bytes: Vec<u8>) -> TagSlot {
    TagSlot::new_parsed(
        slot_id,
        TypedTag::DoAbc2(DoAbc2Tag {
            flags: 1,
            name: SwfString::from_utf8(name),
            abc_data: PayloadSlice::from_owned(abc_bytes),
        }),
    )
}

fn wrap_as3_patch_class(class_name: &str, code: &str) -> String {
    let (hoisted, body) = hoist_as3_imports(code);
    format!(
        "package {{ {AS3_PATCH_IMPORTS}{hoisted}\npublic class {class_name} {{ public static function run(F:Object, root:Object, stage:Stage):* {{\n{body}\nreturn undefined; }} }} }}\n"
    )
}

/// Hoists top-level `import a.b.C;` / `import a.b.*;` statements from an AS3 snippet onto the
/// package header line while replacing their original spans with spaces (preserving all `\n`
/// characters so line numbers remain invariant).
fn hoist_as3_imports(code: &str) -> (String, String) {
    let bytes = code.as_bytes();
    let len = bytes.len();
    let mut hoisted = String::new();
    let mut body = String::with_capacity(len);
    let mut i = 0usize;
    let mut brace_depth = 0usize;
    let mut paren_depth = 0usize;
    let mut bracket_depth = 0usize;
    let mut prev_non_ws: u8 = 0;

    let is_ident_start = |b: u8| b.is_ascii_alphabetic() || b == b'_' || b == b'$';
    let is_ident_cont = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b == b'$';

    while i < len {
        let b = bytes[i];
        if b == b'"' || b == b'\'' {
            let quote = b;
            let start = i;
            i += 1;
            while i < len {
                if bytes[i] == b'\\' {
                    i = (i + 2).min(len);
                } else if bytes[i] == quote {
                    i += 1;
                    break;
                } else {
                    i += 1;
                }
            }
            body.push_str(&code[start..i]);
            prev_non_ws = quote;
            continue;
        }
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            let start = i;
            i += 2;
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            body.push_str(&code[start..i]);
            continue;
        }
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            let start = i;
            i += 2;
            while i + 1 < len && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(len);
            body.push_str(&code[start..i]);
            continue;
        }
        if brace_depth == 0
            && paren_depth == 0
            && bracket_depth == 0
            && prev_non_ws != b'.'
            && i + 6 <= len
            && &bytes[i..i + 6] == b"import"
            && (i == 0 || !is_ident_cont(bytes[i - 1]))
            && (i + 6 == len || !is_ident_cont(bytes[i + 6]))
        {
            let mut j = i + 6;
            while j < len && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j > i + 6 && j < len && is_ident_start(bytes[j]) {
                let path_start = j;
                while j < len && is_ident_cont(bytes[j]) {
                    j += 1;
                }
                let mut valid = true;
                while j < len && bytes[j] == b'.' {
                    j += 1;
                    if j < len && bytes[j] == b'*' {
                        j += 1;
                        break;
                    } else if j < len && is_ident_start(bytes[j]) {
                        while j < len && is_ident_cont(bytes[j]) {
                            j += 1;
                        }
                    } else {
                        valid = false;
                        break;
                    }
                }
                let path_end = j;
                if valid && path_end > path_start {
                    while j < len && (bytes[j] == b' ' || bytes[j] == b'\t' || bytes[j] == b'\r') {
                        j += 1;
                    }
                    let end = if j < len && bytes[j] == b';' {
                        Some(j + 1)
                    } else if j == len
                        || bytes[j] == b'\n'
                        || (bytes[j] == b'/'
                            && j + 1 < len
                            && (bytes[j + 1] == b'/' || bytes[j + 1] == b'*'))
                    {
                        Some(path_end)
                    } else {
                        None
                    };
                    if let Some(end) = end {
                        hoisted.push_str(" import ");
                        hoisted.push_str(&code[path_start..path_end]);
                        hoisted.push(';');
                        for &ch in &bytes[i..end] {
                            if ch == b'\n' || ch == b'\r' {
                                body.push(ch as char);
                            } else {
                                body.push(' ');
                            }
                        }
                        i = end;
                        prev_non_ws = b';';
                        continue;
                    }
                }
            }
        }
        match b {
            b'{' => brace_depth += 1,
            b'}' => brace_depth = brace_depth.saturating_sub(1),
            b'(' => paren_depth += 1,
            b')' => paren_depth = paren_depth.saturating_sub(1),
            b'[' => bracket_depth += 1,
            b']' => bracket_depth = bracket_depth.saturating_sub(1),
            _ => {}
        }
        if !b.is_ascii_whitespace() {
            prev_non_ws = b;
        }
        let ch = code[i..].chars().next().unwrap();
        body.push(ch);
        i += ch.len_utf8();
    }
    (hoisted, body)
}

fn wrap_as2_startup_patch(n: usize, code: &str) -> String {
    let body = replace_as2_root_ident(code);
    format!(
        "var __famG = _global.__fam != undefined ? _global.__fam : _level0.__fam;\nif (__famG != undefined && __famG.done{n} == undefined) {{\n__famG.done{n} = 1; __famG.p{n} = function() {{ var F = __famG.scope(\"p{n}\");\n{body}\n}};\nif (__famG.boot != undefined) {{ __famG.boot({n}, __famG.p{n}); }} else {{ try {{ __famG.p{n}.call(_level0); }} catch (e) {{ __famG.log(\"patch {n} error: \" + e); }} }}\n}}\n"
    )
}

/// Replaces standalone `_root` identifier occurrences with `_level0` without touching strings,
/// backtick raw identifiers, comments, member accesses (`obj._root`), or object literal keys
/// (`{ _root: ... }`).
fn replace_as2_root_ident(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len() + 16);
    let mut i = 0usize;
    let mut prev_non_ws: u8 = 0;
    let is_ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b == b'$';

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' || b == b'\'' || b == b'`' {
            let quote = b;
            let start = i;
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' {
                    i = (i + 2).min(bytes.len());
                } else if bytes[i] == quote {
                    i += 1;
                    break;
                } else {
                    i += 1;
                }
            }
            out.push_str(&src[start..i]);
            prev_non_ws = quote;
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            let start = i;
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            out.push_str(&src[start..i]);
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            let start = i;
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            out.push_str(&src[start..i]);
            continue;
        }
        if i + 5 <= bytes.len()
            && &bytes[i..i + 5] == b"_root"
            && (i == 0 || !is_ident(bytes[i - 1]))
            && (i + 5 == bytes.len() || !is_ident(bytes[i + 5]))
        {
            let is_member_prop = prev_non_ws == b'.';
            let is_obj_key = (prev_non_ws == b'{' || prev_non_ws == b',')
                && next_non_ws_non_comment_byte(bytes, i + 5) == Some(b':');
            if is_member_prop || is_obj_key {
                out.push_str("_root");
            } else {
                out.push_str("_level0");
            }
            prev_non_ws = b'0';
            i += 5;
            continue;
        }
        let ch = src[i..].chars().next().unwrap();
        if !b.is_ascii_whitespace() {
            prev_non_ws = b;
        }
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn next_non_ws_non_comment_byte(bytes: &[u8], mut i: usize) -> Option<u8> {
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
        } else if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
        } else if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
        } else {
            return Some(b);
        }
    }
    None
}

fn remap_wrapped_error_line(msg: &str, wrapper_lines: u32) -> String {
    // Remap `at L:C` or `line L` diagnostics back to user snippet line numbers
    if let Some(pos) = msg.find(" at ") {
        let after = &msg[pos + 4..];
        if let Some(colon) = after.find(':') {
            if let Ok(line) = after[..colon].parse::<u32>() {
                let adj = line.saturating_sub(wrapper_lines).max(1);
                return format!("{} at {adj}{}", &msg[..pos], &after[colon..]);
            }
        }
    }
    if let Some(pos) = msg.find("line ") {
        let after = &msg[pos + 5..];
        let digits = after.bytes().take_while(|b| b.is_ascii_digit()).count();
        if digits > 0 {
            if let Ok(line) = after[..digits].parse::<u32>() {
                let adj = line.saturating_sub(wrapper_lines).max(1);
                return format!("{}line {adj}{}", &msg[..pos], &after[digits..]);
            }
        }
    }
    msg.to_owned()
}

pub(crate) fn is_container_as3(container: &SwfContainer) -> bool {
    for slot in &container.tags {
        if let TagPayload::Parsed(ref typed) = slot.payload {
            match &**typed {
                TypedTag::FileAttributes(fa) if fa.action_script_3 => return true,
                TypedTag::DoAbc(_) | TypedTag::DoAbc2(_) => return true,
                _ => {}
            }
        }
    }
    false
}

fn container_background_rgb(container: &SwfContainer) -> u32 {
    for slot in &container.tags {
        if let TagPayload::Parsed(ref typed) = slot.payload {
            if let TypedTag::SetBackgroundColor(rgb) = &**typed {
                return (u32::from(rgb.r) << 16) | (u32::from(rgb.g) << 8) | u32::from(rgb.b);
            }
        }
    }
    0xFF_FFFF
}

fn estimate_container_script_bytes(container: &SwfContainer) -> u64 {
    let raw = container.raw.as_slice();
    let mut total = 0u64;
    fn accumulate(slots: &[TagSlot], raw: &[u8], total: &mut u64) {
        for slot in slots {
            match &slot.payload {
                TagPayload::Parsed(typed) => match &**typed {
                    TypedTag::DoAbc(s) => *total += s.as_slice(raw).len() as u64,
                    TypedTag::DoAbc2(d) => *total += d.abc_data.as_slice(raw).len() as u64,
                    TypedTag::DoAction(s) => *total += s.as_slice(raw).len() as u64,
                    TypedTag::DoInitAction(d) => *total += d.actions.as_slice(raw).len() as u64,
                    TypedTag::DefineButton(b) => *total += b.actions.as_slice(raw).len() as u64,
                    TypedTag::DefineButton2(b) => {
                        for ca in &b.actions {
                            *total += ca.action_bytes.as_slice(raw).len() as u64;
                        }
                    }
                    TypedTag::PlaceObject2(p) => {
                        if let Some(ref ca) = p.clip_actions {
                            for rec in &ca.records {
                                *total += rec.action_bytes.as_slice(raw).len() as u64;
                            }
                        }
                    }
                    TypedTag::PlaceObject3(p)
                    | TypedTag::PlaceObject4(afdec_swf::tag::PlaceObject4Tag { base: p, .. }) => {
                        if let Some(ref ca) = p.clip_actions {
                            for rec in &ca.records {
                                *total += rec.action_bytes.as_slice(raw).len() as u64;
                            }
                        }
                    }
                    TypedTag::DefineSprite(sp) => accumulate(&sp.sub_tags, raw, total),
                    _ => {}
                },
                TagPayload::Opaque { span, owned, .. } if slot.code > 94 && slot.code != FAM_META_TAG_CODE => {
                    let len = match owned {
                        Some(b) => b.len(),
                        None => span.len() as usize,
                    };
                    *total += len as u64;
                }
                _ => {}
            }
        }
    }
    accumulate(&container.tags, raw, &mut total);
    total
}

pub(crate) fn max_character_id(container: &SwfContainer) -> u16 {
    let mut max_id = 0u16;
    for slot in &container.tags {
        for cid in slot.defined_ids() {
            max_id = max_id.max(cid.0);
        }
        for cid in slot.referenced_ids() {
            max_id = max_id.max(cid.0);
        }
        for &cid in slot.shape_bitmap_refs() {
            max_id = max_id.max(cid.0);
        }
    }
    max_id
}

pub(crate) fn free_root_depth(container: &SwfContainer) -> u16 {
    let mut max_depth = 0u16;
    for slot in &container.tags {
        if let TagPayload::Parsed(ref typed) = slot.payload {
            match &**typed {
                TypedTag::PlaceObject(p) => max_depth = max_depth.max(p.depth),
                TypedTag::PlaceObject2(p) => max_depth = max_depth.max(p.depth),
                TypedTag::PlaceObject3(p)
                | TypedTag::PlaceObject4(afdec_swf::tag::PlaceObject4Tag { base: p, .. }) => {
                    max_depth = max_depth.max(p.depth)
                }
                _ => {}
            }
        }
    }
    max_depth.saturating_add(100).min(65_000)
}

pub(crate) fn first_show_frame_index(container: &SwfContainer) -> usize {
    container
        .tags
        .iter()
        .position(|t| t.code == tag_code::SHOW_FRAME)
        .unwrap_or_else(|| container.tags.len().saturating_sub(1))
}

pub(crate) fn head_end_index(container: &SwfContainer) -> usize {
    let mut pos = 0usize;
    for (i, slot) in container.tags.iter().enumerate() {
        if matches!(
            slot.code,
            tag_code::FILE_ATTRIBUTES
                | tag_code::METADATA
                | tag_code::SET_BACKGROUND_COLOR
                | tag_code::SCRIPT_LIMITS
                | tag_code::PROTECT
                | tag_code::ENABLE_DEBUGGER
                | 63
                | tag_code::ENABLE_DEBUGGER2
                | tag_code::PRODUCT_INFO
                | tag_code::DEFINE_SCENE_AND_FRAME_LABEL_DATA
        ) {
            pos = i + 1;
        } else {
            break;
        }
    }
    pos
}

pub(crate) fn alloc_tag_slot_id(container: &SwfContainer) -> TagSlotId {
    let max_slot = container
        .tags
        .iter()
        .map(|t| t.slot_id.0)
        .max()
        .unwrap_or(0);
    TagSlotId(max_slot.saturating_add(1))
}

fn tag_raw_body<'a>(slot: &'a TagSlot, raw: &'a [u8]) -> &'a [u8] {
    match &slot.payload {
        TagPayload::Opaque {
            span,
            owned: Some(b),
            ..
        } => {
            let _ = span;
            b.as_ref()
        }
        TagPayload::Opaque {
            span, owned: None, ..
        } => span.slice(raw),
        TagPayload::Parsed(_) => slot
            .origin
            .map(|o| o.body_span)
            .unwrap_or(ByteSpan::EMPTY)
            .slice(raw),
    }
}

/// Pure-Rust FIPS 180-4 SHA-1 hex digest (40 lowercase hex chars) for `.famcache` key compatibility.
fn sha1_hex(data: &[u8]) -> String {
    let mut h0: u32 = 0x6745_2301;
    let mut h1: u32 = 0xEFCD_AB89;
    let mut h2: u32 = 0x98BA_DCFE;
    let mut h3: u32 = 0x1032_5476;
    let mut h4: u32 = 0xC3D2_E1F0;

    let process_block = |block: &[u8; 64],
                         h0: &mut u32,
                         h1: &mut u32,
                         h2: &mut u32,
                         h3: &mut u32,
                         h4: &mut u32| {
        let mut w = [0u32; 80];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let (mut a, mut b, mut c, mut d, mut e) = (*h0, *h1, *h2, *h3, *h4);
        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5A82_7999u32),
                20..=39 => (b ^ c ^ d, 0x6ED9_EBA1u32),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDCu32),
                _ => (b ^ c ^ d, 0xCA62_C1D6u32),
            };
            let temp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }
        *h0 = h0.wrapping_add(a);
        *h1 = h1.wrapping_add(b);
        *h2 = h2.wrapping_add(c);
        *h3 = h3.wrapping_add(d);
        *h4 = h4.wrapping_add(e);
    };

    let mut chunks = data.chunks_exact(64);
    for chunk in &mut chunks {
        let mut blk = [0u8; 64];
        blk.copy_from_slice(chunk);
        process_block(&blk, &mut h0, &mut h1, &mut h2, &mut h3, &mut h4);
    }

    let rem = chunks.remainder();
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut tail = [0u8; 128];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    let total_tail = if rem.len() < 56 { 64 } else { 128 };
    tail[total_tail - 8..total_tail].copy_from_slice(&bit_len.to_be_bytes());
    for blk_slice in tail[..total_tail].chunks_exact(64) {
        let mut blk = [0u8; 64];
        blk.copy_from_slice(blk_slice);
        process_block(&blk, &mut h0, &mut h1, &mut h2, &mut h3, &mut h4);
    }

    format!("{h0:08x}{h1:08x}{h2:08x}{h3:08x}{h4:08x}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builder::{AuthorVmKind, MovieBuildSpec, MovieBuilder};
    use crate::combiner::{combine_multi_swf, CombineSwfItem, HostCombineSwfRequest};
    use afdec_swf::tag::DoAbc2Tag;

    fn make_minimal_avm1_swf() -> SwfContainer {
        let bytes = MovieBuilder::build_swf_bytes(&MovieBuildSpec::avm1(550.0, 400.0, 30.0))
            .expect("build minimal avm1");
        parse_swf(&bytes).expect("reparse minimal avm1")
    }

    fn make_minimal_avm2_swf() -> SwfContainer {
        let bytes = MovieBuilder::build_swf_bytes(&MovieBuildSpec {
            vm: AuthorVmKind::Avm2,
            swf_version: 10,
            width_px: 550.0,
            height_px: 400.0,
            fps: 30.0,
            ..MovieBuildSpec::default()
        })
        .expect("build minimal avm2");
        let mut container = parse_swf(&bytes).expect("reparse minimal avm2");
        container.tags.retain(|t| {
            !matches!(
                &t.payload,
                TagPayload::Parsed(p) if matches!(p.as_ref(), TypedTag::DoAbc2(_))
            )
        });
        container
    }

    #[test]
    fn strip_fam_bundle_tags_removes_meta_generated_and_hoisted_abcs() {
        let mut c = make_minimal_avm2_swf();
        let meta_bytes = serde_json::to_vec(&json!({
            "v": 2,
            "app": "FlashAIMaster",
            "tags": 2,
            "head_tags": 2,
            "patches": []
        }))
        .unwrap();
        c.tags.insert(
            1,
            TagSlot::new_parsed(
                TagSlotId(10),
                TypedTag::DoAbc2(DoAbc2Tag {
                    flags: 1,
                    name: SwfString::from_utf8("fam"),
                    abc_data: PayloadSlice::from_owned(vec![0x10, 0x00, 0x2E, 0x00]),
                }),
            ),
        );
        c.tags.insert(
            2,
            TagSlot::new_parsed(
                TagSlotId(11),
                TypedTag::DoAbc2(DoAbc2Tag {
                    flags: 1,
                    name: SwfString::from_utf8("famcfg"),
                    abc_data: PayloadSlice::from_owned(vec![0x10, 0x00, 0x2E, 0x00]),
                }),
            ),
        );
        let sf = first_show_frame_index(&c);
        c.tags.splice(
            sf..sf,
            vec![
                TagSlot::new_opaque(
                    TagSlotId(12),
                    FAM_META_TAG_CODE,
                    meta_bytes,
                    HeaderEncoding::ForcedLong,
                ),
                TagSlot::new_parsed(
                    TagSlotId(13),
                    TypedTag::DoAction(PayloadSlice::from_owned(vec![0x00])),
                ),
                TagSlot::new_parsed(
                    TagSlotId(14),
                    TypedTag::DoAction(PayloadSlice::from_owned(vec![0x00])),
                ),
            ],
        );
        let (bytes, _) = emit_swf(&c, &EmitOptions::default()).unwrap();
        let mut parsed = parse_swf(&bytes).unwrap();
        let (stripped, meta) = strip_fam_bundle_tags(&mut parsed);
        assert!(stripped);
        assert!(meta.is_some());
        assert!(!parsed.tags.iter().any(|t| t.code == FAM_META_TAG_CODE));
        assert!(!parsed.tags.iter().any(|t| t.code == tag_code::DO_ACTION));
        assert!(!parsed.tags.iter().any(|t| matches!(
            &t.payload,
            TagPayload::Parsed(b) if matches!(&**b, TypedTag::DoAbc2(d) if matches!(d.name.as_str(), "fam" | "famcfg"))
        )));
        assert_eq!(parsed.tags.last().map(|t| t.code), Some(tag_code::END));
    }

    #[test]
    fn combine_multi_swf_strips_avm1_child_fam_bundle_tags() {
        let dir = std::env::temp_dir().join(format!("afdec_p05_test_{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let entry_path = dir.join("entry.swf");
        let child_path = dir.join("child.mod.swf");
        let out_path = dir.join("out.combined.swf");

        let entry = make_minimal_avm1_swf();
        let (entry_bytes, _) = emit_swf(&entry, &EmitOptions::default()).unwrap();
        fs::write(&entry_path, &entry_bytes).unwrap();

        let mut child = make_minimal_avm1_swf();
        let meta_bytes = serde_json::to_vec(&json!({
            "v": 2,
            "app": "FlashAIMaster",
            "tags": 1,
            "patches": []
        }))
        .unwrap();
        let head = head_end_index(&child);
        child.tags.splice(
            head..head,
            vec![
                TagSlot::new_opaque(
                    TagSlotId(20),
                    FAM_META_TAG_CODE,
                    meta_bytes,
                    HeaderEncoding::ForcedLong,
                ),
                TagSlot::new_parsed(
                    TagSlotId(21),
                    TypedTag::DoAction(PayloadSlice::from_owned(vec![
                        0x96, 0x08, 0x00, 0x00, b'F', b'A', b'M', b'O', b'L', b'D', 0x00, 0x17,
                        0x00,
                    ])),
                ),
            ],
        );
        let (child_bytes, _) = emit_swf(&child, &EmitOptions::default()).unwrap();
        fs::write(&child_path, &child_bytes).unwrap();

        let pack_tpl = "if (_global.__famPack == undefined) { _global.__famPack = {T:__FAM_TABLE__, W:__FAM_WILD__}; }";
        let res = combine_multi_swf(&HostCombineSwfRequest {
            entry_path: entry_path.to_string_lossy().into_owned(),
            items: vec![CombineSwfItem {
                path: child_path.to_string_lossy().into_owned(),
                rel: "child.mod.swf".to_owned(),
                aliases: vec![],
            }],
            out_path: out_path.to_string_lossy().into_owned(),
            fam_loader_template: None,
            fam_url_loader_template: None,
            pack_as2_template: Some(pack_tpl.to_owned()),
        })
        .expect("combine_multi_swf should succeed on avm1 .mod.swf child");
        assert_eq!(res.embedded, 1);

        let out_raw = fs::read(&out_path).unwrap();
        let out_swf = parse_swf(&out_raw).unwrap();
        // Ensure child's FAM_META and its generated DoAction ("FAMOLD") were stripped before sprite wrapping.
        assert!(!out_swf.tags.iter().any(|t| t.code == FAM_META_TAG_CODE));
        assert!(
            !out_raw.windows(6).any(|w| w == b"FAMOLD"),
            "stripped child FAM DoAction must not remain in combined SWF"
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
