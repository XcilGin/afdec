//! Millisecond Standalone Asset Bundle Exporter (`export_asset_bundle`) and Native Audio
//! (`DefineSound(14)` MP3 / RIFF WAV PCM) Synthesis for Runtime Zero-Restart Hot-Materialization.

use crate::builder::sort_compilation_units_topologically;
use crate::error::AuthorError;
use crate::host_bundle::make_lazy_do_abc2;
use crate::patch_compiler::PatchDomainEnv;
use afdec_avm2::codec::{emit_abc, AbcEmitOptions};
use afdec_avm2::{
    compile_parsed_unit_with_options, parse_compilation_unit, verify_abc, AbcFileSnapshot,
    Avm2CompileOptions,
};
use afdec_core::{
    AbcId, AfdecUri, CharacterId, EntityTarget, Rgb, SymbolSelector, SymbolTarget, TagSlotId,
};
use afdec_graph::{MovieSnapshot, SymbolKind, VmKind, WorkspaceGraph};
use afdec_swf::tag::{AssetExport, ExportAssetsTag, FileAttributesTag, SymbolClassTag};
use afdec_swf::{
    emit_swf, parse_swf, tag_code, Compression, EmitOptions, HeaderEncoding, SwfCodepage,
    SwfString, TagPayload, TagSlot, TypedTag,
};
use rustc_hash::{FxHashMap, FxHashSet};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};
use std::path::Path;

/// Options controlling standalone `.swf` asset package extraction ([`export_asset_bundle`]).
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct AssetBundleExportOptions {
    /// Target movie alias when `uris` is empty (exports all library symbols/assets of that movie).
    #[serde(default)]
    pub movie_alias: Option<String>,
    /// Root symbol / asset / binary URIs to extract (along with their full transitive `CharacterId` closure).
    #[serde(default)]
    pub uris: Vec<AfdecUri>,
    /// When `true`, includes bound AVM1 `DoInitAction` scripts or synthesizes `avmplus`-verified AVM2
    /// stub classes for every `SymbolClass` binding so the bundle runs standalone in a fresh `ApplicationDomain`.
    /// Leave `false` (default) for lightweight zero-collision hot-loading into `ApplicationDomain.currentDomain`.
    #[serde(default)]
    pub include_code: bool,
    /// When `true`, compresses the exported `.swf` with Zlib (`CWS`); `false` emits `FWS` for zero-inflate `loadBytes`.
    #[serde(default)]
    pub compress: bool,
    /// Optional filesystem path to write the exported `.swf` atomically.
    #[serde(default)]
    pub out_path: Option<String>,
}

/// Telemetry and exported bytes produced by [`export_asset_bundle`].
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct AssetBundleExportOutput {
    pub movie: String,
    pub root_character_ids: Vec<CharacterId>,
    pub exported_character_ids: Vec<CharacterId>,
    pub symbol_bindings: BTreeMap<u16, String>,
    pub as2_exports: BTreeMap<u16, Vec<String>>,
    pub tag_count: usize,
    pub bytes_len: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub out_path: Option<String>,
    /// Raw `.swf` bytes (omitted from JSON wire structs when caller writes to `out_path` or base64-encodes separately).
    #[serde(skip)]
    pub swf_bytes: Vec<u8>,
}

/// Extracts the minimal transitive `CharacterId` dependency closure of `opts.uris` from `ws`
/// in Define-Before-Use topological order and emits a verified standalone `.swf` asset bundle.
pub fn export_asset_bundle(
    ws: &WorkspaceGraph,
    opts: &AssetBundleExportOptions,
) -> Result<AssetBundleExportOutput, AuthorError> {
    let movie_alias = if let Some(first_uri) = opts.uris.first() {
        first_uri.movie.as_str()
    } else if let Some(ref alias) = opts.movie_alias {
        alias.as_str()
    } else {
        return Err(AuthorError::InvalidSpec(
            "asset bundle export requires at least one URI in `uris` or `movie_alias`".to_owned(),
        ));
    };

    let movie_id = ws.movie_id_by_alias(movie_alias)?;
    let movie = ws
        .movies
        .get(&movie_id)
        .ok_or_else(|| AuthorError::InvalidSpec(format!("movie `{movie_alias}` not found")))?;

    for uri in &opts.uris {
        if uri.movie != movie.alias {
            return Err(AuthorError::InvalidSpec(format!(
                "all URIs in a single asset bundle export must belong to movie `{}`, found `{}`",
                movie.alias, uri.movie
            )));
        }
    }

    // 1. Resolve root CharacterIds
    let mut root_ids: Vec<CharacterId> = Vec::new();
    if opts.uris.is_empty() {
        root_ids.extend(movie.symbols.keys().copied());
    } else {
        for uri in &opts.uris {
            let cid = resolve_bundle_target_cid(movie, uri)?;
            if !root_ids.contains(&cid) {
                root_ids.push(cid);
            }
        }
    }
    if root_ids.is_empty() {
        return Err(AuthorError::InvalidSpec(format!(
            "no exportable character definitions resolved in movie `{}`",
            movie.alias
        )));
    }

    // 2. Index `CharacterId -> defining tag indices` across `movie.container.tags`
    let mut def_tag_by_cid: FxHashMap<CharacterId, usize> = FxHashMap::default();
    for (t_idx, slot) in movie.container.tags.iter().enumerate() {
        for cid in slot.defined_ids() {
            if !cid.is_stage() {
                def_tag_by_cid.entry(cid).or_insert(t_idx);
            }
        }
    }

    // 3. Compute full transitive dependency closure (`DefineShape -> Bitmap`, `DefineText -> Font`,
    //    `DefineButton -> children & sounds`, `DefineSprite -> sub-tag refs`).
    let mut needed_cids: FxHashSet<CharacterId> = FxHashSet::default();
    let mut queue: VecDeque<CharacterId> = VecDeque::new();
    for &rcid in &root_ids {
        if !rcid.is_stage() && needed_cids.insert(rcid) {
            queue.push_back(rcid);
        }
    }

    // Pre-scan companion tags (`DefineButtonSound`) because `DefineButtonSound` references BOTH
    // `button_id` AND up to 4 sound `CharacterId`s!
    let mut button_sound_deps: FxHashMap<CharacterId, Vec<CharacterId>> = FxHashMap::default();
    for slot in &movie.container.tags {
        if let TagPayload::Parsed(ref typed) = slot.payload {
            if let TypedTag::DefineButtonSound(ref bs) = **typed {
                let mut sids = Vec::new();
                for entry in [
                    &bs.over_up_to_idle,
                    &bs.idle_to_over_up,
                    &bs.over_up_to_over_down,
                    &bs.over_down_to_over_up,
                ]
                .into_iter()
                .flatten()
                {
                    if !entry.0.is_stage() {
                        sids.push(entry.0);
                    }
                }
                if !sids.is_empty() {
                    button_sound_deps
                        .entry(bs.button_id)
                        .or_default()
                        .extend(sids);
                }
            }
        }
    }

    while let Some(cid) = queue.pop_front() {
        if let Some(&t_idx) = def_tag_by_cid.get(&cid) {
            let slot = &movie.container.tags[t_idx];
            for dep in slot.referenced_ids() {
                if !dep.is_stage()
                    && dep != CharacterId::INVALID_BITMAP_SENTINEL
                    && def_tag_by_cid.contains_key(&dep)
                    && needed_cids.insert(dep)
                {
                    queue.push_back(dep);
                }
            }
            for &bmp_dep in slot.shape_bitmap_refs() {
                if !bmp_dep.is_stage()
                    && bmp_dep != CharacterId::INVALID_BITMAP_SENTINEL
                    && def_tag_by_cid.contains_key(&bmp_dep)
                    && needed_cids.insert(bmp_dep)
                {
                    queue.push_back(bmp_dep);
                }
            }
        }
        if let Some(sids) = button_sound_deps.get(&cid) {
            for &sid in sids {
                if def_tag_by_cid.contains_key(&sid) && needed_cids.insert(sid) {
                    queue.push_back(sid);
                }
            }
        }
    }

    // 4. Select defining tags + companion metadata tags (`JpegTables`, `DefineFontInfo/AlignZones/Name`,
    //    `CsmTextSettings`, `DefineButtonCxform`, `DefineButtonSound`, `DefineScalingGrid`, and
    //    AVM1 `DoInitAction` when `opts.include_code`).
    let needs_jpeg_tables = needed_cids.iter().any(|cid| {
        def_tag_by_cid
            .get(cid)
            .is_some_and(|&idx| movie.container.tags[idx].code == tag_code::DEFINE_BITS)
    });

    let mut selected_slots: Vec<TagSlot> = Vec::new();
    let mut next_slot_num = 1u32;
    let mut alloc_slot = || {
        let id = TagSlotId(next_slot_num);
        next_slot_num = next_slot_num.saturating_add(1);
        id
    };

    let is_as3 = movie.vm != VmKind::Avm1;
    let orig_fa = movie.container.tags.iter().find_map(|s| {
        if let TagPayload::Parsed(ref t) = s.payload {
            if let TypedTag::FileAttributes(fa) = **t {
                return Some(fa);
            }
        }
        None
    });
    if movie.container.header.version >= 8 || is_as3 || orig_fa.is_some() {
        let mut fa = orig_fa.unwrap_or_else(|| FileAttributesTag::from_bytes([0, 0, 0, 0]));
        fa.has_metadata = false;
        fa.action_script_3 = is_as3;
        selected_slots.push(TagSlot::new_parsed(
            alloc_slot(),
            TypedTag::FileAttributes(fa),
        ));
    }

    // Preserve SetBackgroundColor if present
    if let Some(bg) = movie.container.tags.iter().find_map(|s| {
        if let TagPayload::Parsed(ref t) = s.payload {
            if let TypedTag::SetBackgroundColor(c) = **t {
                return Some(c);
            }
        }
        None
    }) {
        selected_slots.push(TagSlot::new_parsed(
            alloc_slot(),
            TypedTag::SetBackgroundColor(bg),
        ));
    } else {
        selected_slots.push(TagSlot::new_parsed(
            alloc_slot(),
            TypedTag::SetBackgroundColor(Rgb {
                r: 255,
                g: 255,
                b: 255,
            }),
        ));
    }

    // Topologically order `needed_cids` so Define-Before-Use holds even if `movie.container.tags`
    // was mutated out-of-order prior to export.
    let ordered_cids = topo_sort_characters(movie, &needed_cids, &def_tag_by_cid);
    let mut emitted_jpeg_tables = false;
    let mut emitted_cids: FxHashSet<CharacterId> = FxHashSet::default();

    if needs_jpeg_tables {
        if let Some(jt_slot) = movie
            .container
            .tags
            .iter()
            .find(|s| s.code == tag_code::JPEG_TABLES)
        {
            let mut cloned = jt_slot.clone();
            cloned.slot_id = alloc_slot();
            selected_slots.push(cloned);
            emitted_jpeg_tables = true;
        }
    }
    let _ = emitted_jpeg_tables;

    // Group companion tags by primary target CharacterId
    let mut companions_by_cid: FxHashMap<CharacterId, Vec<usize>> = FxHashMap::default();
    let mut init_actions_by_cid: FxHashMap<CharacterId, Vec<usize>> = FxHashMap::default();
    for (idx, slot) in movie.container.tags.iter().enumerate() {
        let TagPayload::Parsed(ref typed) = slot.payload else {
            continue;
        };
        match &**typed {
            TypedTag::DefineFontInfo(f) => {
                companions_by_cid.entry(f.font_id).or_default().push(idx);
            }
            TypedTag::DefineFontAlignZones(f) => {
                companions_by_cid.entry(f.font_id).or_default().push(idx);
            }
            TypedTag::DefineFontName(f) => {
                companions_by_cid.entry(f.font_id).or_default().push(idx);
            }
            TypedTag::CsmTextSettings(c) => {
                companions_by_cid.entry(c.text_id).or_default().push(idx);
            }
            TypedTag::DefineButtonCxform(b) => {
                companions_by_cid.entry(b.button_id).or_default().push(idx);
            }
            TypedTag::DefineButtonSound(b) => {
                companions_by_cid.entry(b.button_id).or_default().push(idx);
            }
            TypedTag::DefineScalingGrid(g) => {
                companions_by_cid
                    .entry(g.character_id)
                    .or_default()
                    .push(idx);
            }
            TypedTag::DoInitAction(init) if !is_as3 && opts.include_code => {
                init_actions_by_cid
                    .entry(init.sprite_id)
                    .or_default()
                    .push(idx);
            }
            _ => {}
        }
    }

    for &cid in &ordered_cids {
        if !emitted_cids.insert(cid) {
            continue;
        }
        if let Some(&def_idx) = def_tag_by_cid.get(&cid) {
            let mut cloned = movie.container.tags[def_idx].clone();
            cloned.slot_id = alloc_slot();
            selected_slots.push(cloned);
        }
        if let Some(comp_indices) = companions_by_cid.get(&cid) {
            for &c_idx in comp_indices {
                let mut cloned = movie.container.tags[c_idx].clone();
                cloned.slot_id = alloc_slot();
                selected_slots.push(cloned);
            }
        }
    }

    // 5. Collect `SymbolClass` / `ExportAssets` bindings for included characters
    let mut symbol_bindings: BTreeMap<u16, String> = BTreeMap::new();
    let mut as2_exports: BTreeMap<u16, Vec<String>> = BTreeMap::new();
    for &cid in &ordered_cids {
        if let Some(cls) = movie.as3_symbol_bindings.get(&cid) {
            symbol_bindings.insert(cid.0, cls.clone());
        }
        if let Some(exps) = movie.as2_exports.get(&cid) {
            if !exps.is_empty() {
                as2_exports.insert(cid.0, exps.clone());
            }
        }
    }

    // Ensure requested root symbols without any existing binding still receive a deterministic
    // export name / class binding when exported as an asset package!
    for &rcid in &root_ids {
        if is_as3 {
            symbol_bindings
                .entry(rcid.0)
                .or_insert_with(|| format!("ExportedAsset_{}", rcid.0));
        } else {
            as2_exports
                .entry(rcid.0)
                .or_insert_with(|| vec![format!("ExportedAsset_{}", rcid.0)]);
        }
    }

    // 6. Optional standalone code synthesis / preservation (`opts.include_code`)
    if is_as3 && opts.include_code && !symbol_bindings.is_empty() {
        let stub_abc_bytes = synthesize_avm2_asset_stub_abc(movie, &symbol_bindings)?;
        selected_slots.push(make_lazy_do_abc2(
            alloc_slot(),
            "asset_bundle",
            stub_abc_bytes,
        ));
    } else if !is_as3 && opts.include_code {
        for &cid in &ordered_cids {
            if let Some(indices) = init_actions_by_cid.get(&cid) {
                for &ia_idx in indices {
                    let mut cloned = movie.container.tags[ia_idx].clone();
                    cloned.slot_id = alloc_slot();
                    selected_slots.push(cloned);
                }
            }
        }
    }

    if !as2_exports.is_empty() {
        let export_cp = if movie.container.header.version <= 5 {
            movie.legacy_codepage
        } else {
            SwfCodepage::Utf8
        };
        let mut exports = Vec::new();
        for (&id_u16, names) in &as2_exports {
            for nm in names {
                exports.push(AssetExport {
                    id: CharacterId(id_u16),
                    name: SwfString::encode_for_codepage(nm, export_cp),
                });
            }
        }
        selected_slots.push(TagSlot::new_parsed(
            alloc_slot(),
            TypedTag::ExportAssets(ExportAssetsTag { exports }),
        ));
    }

    if !symbol_bindings.is_empty() && is_as3 {
        let symbols: Vec<AssetExport> = symbol_bindings
            .iter()
            .map(|(&id_u16, cls_name)| AssetExport {
                id: CharacterId(id_u16),
                name: SwfString::from_utf8(cls_name),
            })
            .collect();
        selected_slots.push(TagSlot::new_parsed(
            alloc_slot(),
            TypedTag::SymbolClass(SymbolClassTag { symbols }),
        ));
    }

    selected_slots.push(TagSlot::new_parsed(alloc_slot(), TypedTag::ShowFrame));
    selected_slots.push(TagSlot::new_parsed(alloc_slot(), TypedTag::End));

    let tag_count = selected_slots.len();
    let header_version = if is_as3 {
        movie.container.header.version.max(9)
    } else {
        movie.container.header.version.max(6)
    };
    let mut bundle_container = movie.container.clone();
    bundle_container.header.compression = if opts.compress {
        Compression::Zlib
    } else {
        Compression::None
    };
    bundle_container.header.version = header_version;
    bundle_container.header.frame_count = 1;
    bundle_container.header.dirty = true;
    bundle_container.tags = selected_slots;
    bundle_container.trailing_bytes = None;
    bundle_container.cluster_constraints.clear();

    let target_compression = Some(if opts.compress {
        Compression::Zlib
    } else {
        Compression::None
    });
    let (swf_bytes, _) = emit_swf(
        &bundle_container,
        &EmitOptions {
            target_compression,
            preserve_trailing_bytes: false,
            ..EmitOptions::default()
        },
    )?;

    // Fast structural self-check on emitted bundle header & tag framing
    let _ = parse_swf(&swf_bytes)?;

    if let Some(ref out_p) = opts.out_path {
        crate::output::write_atomic(Path::new(out_p), &swf_bytes).map_err(|e| AuthorError::Io {
            path: out_p.clone(),
            detail: e.to_string(),
        })?;
    }

    Ok(AssetBundleExportOutput {
        movie: movie.alias.clone(),
        root_character_ids: root_ids,
        exported_character_ids: ordered_cids,
        symbol_bindings,
        as2_exports,
        tag_count,
        bytes_len: swf_bytes.len(),
        out_path: opts.out_path.clone(),
        swf_bytes,
    })
}

fn resolve_bundle_target_cid(
    movie: &MovieSnapshot,
    uri: &AfdecUri,
) -> Result<CharacterId, AuthorError> {
    match &uri.entity {
        EntityTarget::Stage => Err(AuthorError::InvalidSpec(
            "stage cannot be exported as a standalone symbol; specify library symbol/asset URIs"
                .to_owned(),
        )),
        EntityTarget::Symbol(sel) => {
            let cid = match sel {
                SymbolSelector::Id(id) => *id,
                SymbolSelector::Name(name) => movie
                    .resolve_symbol_target(&SymbolTarget::Symbol(SymbolSelector::Name(
                        name.clone(),
                    )))
                    .map_err(AuthorError::from)?,
            };
            if !movie.symbols.contains_key(&cid) {
                return Err(AuthorError::InvalidSpec(format!(
                    "symbol #{0} not found in movie `{1}`",
                    cid.0, movie.alias
                )));
            }
            Ok(cid)
        }
        EntityTarget::Asset { id, .. } | EntityTarget::Binary(id) => {
            let exists = movie
                .container
                .tags
                .iter()
                .any(|s| s.defined_ids().contains(id));
            if !exists {
                return Err(AuthorError::InvalidSpec(format!(
                    "asset #{0} not found in movie `{1}`",
                    id.0, movie.alias
                )));
            }
            Ok(*id)
        }
        other => Err(AuthorError::InvalidSpec(format!(
            "unsupported URI target `{other:?}` for asset bundle export"
        ))),
    }
}

fn topo_sort_characters(
    movie: &MovieSnapshot,
    needed: &FxHashSet<CharacterId>,
    def_tag_by_cid: &FxHashMap<CharacterId, usize>,
) -> Vec<CharacterId> {
    let mut in_order: Vec<CharacterId> = needed.iter().copied().collect();
    in_order.sort_by_key(|cid| def_tag_by_cid.get(cid).copied().unwrap_or(usize::MAX));

    let mut visited: FxHashSet<CharacterId> = FxHashSet::default();
    let mut visiting: FxHashSet<CharacterId> = FxHashSet::default();
    let mut out: Vec<CharacterId> = Vec::with_capacity(in_order.len());

    fn dfs(
        cid: CharacterId,
        movie: &MovieSnapshot,
        needed: &FxHashSet<CharacterId>,
        def_tag_by_cid: &FxHashMap<CharacterId, usize>,
        visiting: &mut FxHashSet<CharacterId>,
        visited: &mut FxHashSet<CharacterId>,
        out: &mut Vec<CharacterId>,
    ) {
        if visited.contains(&cid) || !visiting.insert(cid) {
            return;
        }
        if let Some(&t_idx) = def_tag_by_cid.get(&cid) {
            let slot = &movie.container.tags[t_idx];
            for dep in slot.referenced_ids() {
                if needed.contains(&dep) {
                    dfs(dep, movie, needed, def_tag_by_cid, visiting, visited, out);
                }
            }
            for &bdep in slot.shape_bitmap_refs() {
                if needed.contains(&bdep) {
                    dfs(bdep, movie, needed, def_tag_by_cid, visiting, visited, out);
                }
            }
        }
        visiting.remove(&cid);
        visited.insert(cid);
        out.push(cid);
    }

    for cid in in_order {
        dfs(
            cid,
            movie,
            needed,
            def_tag_by_cid,
            &mut visiting,
            &mut visited,
            &mut out,
        );
    }
    out
}

fn synthesize_avm2_asset_stub_abc(
    movie: &MovieSnapshot,
    bindings: &BTreeMap<u16, String>,
) -> Result<Vec<u8>, AuthorError> {
    let mut raw_units = Vec::with_capacity(bindings.len());
    for (&id_u16, qname) in bindings {
        let cid = CharacterId(id_u16);
        let (pkg, short_name) = match qname.rfind('.') {
            Some(dot) => (&qname[..dot], &qname[dot + 1..]),
            None => ("", qname.as_str()),
        };
        let tag_code_opt = movie.container.tags.iter().find_map(|s| {
            s.defined_ids()
                .contains(&cid)
                .then_some(s.code)
        });
        let sym_kind = movie.symbols.get(&cid).map(|e| e.kind);
        let (import_stmt, super_cls, ctor_body) = match (sym_kind, tag_code_opt) {
            (Some(SymbolKind::Button), _) => (
                "import flash.display.SimpleButton;",
                "SimpleButton",
                "super();",
            ),
            (Some(SymbolKind::Bitmap), _)
            | (
                _,
                Some(
                    tag_code::DEFINE_BITS
                    | tag_code::DEFINE_BITS_JPEG2
                    | tag_code::DEFINE_BITS_JPEG3
                    | tag_code::DEFINE_BITS_JPEG4
                    | tag_code::DEFINE_BITS_LOSSLESS
                    | tag_code::DEFINE_BITS_LOSSLESS2,
                ),
            ) => (
                "import flash.display.BitmapData;",
                "BitmapData",
                "super(w, h);",
            ),
            (Some(SymbolKind::Font), _)
            | (
                _,
                Some(
                    tag_code::DEFINE_FONT
                    | tag_code::DEFINE_FONT2
                    | tag_code::DEFINE_FONT3
                    | tag_code::DEFINE_FONT4,
                ),
            ) => ("import flash.text.Font;", "Font", "super();"),
            (_, Some(tag_code::DEFINE_SOUND)) => {
                ("import flash.media.Sound;", "Sound", "super();")
            }
            (_, Some(tag_code::DEFINE_BINARY_DATA)) => (
                "import flash.utils.ByteArray;",
                "ByteArray",
                "super();",
            ),
            _ => (
                "import flash.display.MovieClip;",
                "MovieClip",
                "super();",
            ),
        };
        let ctor_params = if super_cls == "BitmapData" {
            "w:int = 1, h:int = 1"
        } else {
            ""
        };
        let pkg_header = if pkg.is_empty() {
            "package".to_owned()
        } else {
            format!("package {pkg}")
        };
        let src = format!(
            "{pkg_header} {{\n    {import_stmt}\n    public dynamic class {short_name} extends {super_cls} {{\n        public function {short_name}({ctor_params}) {{\n            {ctor_body}\n        }}\n    }}\n}}\n"
        );
        raw_units.push(parse_compilation_unit(&src)?);
    }

    let builtin_env = PatchDomainEnv::new(None, None);
    let mut abc = AbcFileSnapshot::new_empty(AbcId(0), TagSlotId(1), "asset_bundle");
    let sorted = sort_compilation_units_topologically(raw_units)?;
    for u in &sorted {
        compile_parsed_unit_with_options(
            &mut abc,
            u,
            Some(&builtin_env),
            "asset_bundle",
            Avm2CompileOptions::default(),
        )?;
    }
    let rep = verify_abc(&abc, Some(&builtin_env), "asset_bundle");
    if !rep.ok {
        return Err(AuthorError::VerificationFailed { report: rep });
    }
    let (bytes, _) = emit_abc(&abc, &AbcEmitOptions { compact_pools: true })?;
    Ok(bytes)
}

// ============================================================================
// Native `DefineSound(14)` Audio Tag Encoder (MP3 & RIFF WAV PCM)
// ============================================================================

/// Summary of a synthesized SWF `DefineSound(14)` tag.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EncodedSoundMeta {
    pub format_code: u8,
    pub sample_rate_hz: u32,
    pub is_16bit: bool,
    pub is_stereo: bool,
    pub sample_count: u32,
}

/// Encodes raw `.mp3` or RIFF `.wav` (8-bit / 16-bit PCM, auto-resampling non-SWF sample rates to
/// `11025` / `22050` / `44100` Hz) into a valid Tier-2 SWF `DefineSound(14)` [`TagSlot`].
pub fn build_define_sound_tag(
    slot_id: TagSlotId,
    char_id: CharacterId,
    audio_bytes: &[u8],
) -> Result<(TagSlot, EncodedSoundMeta), AuthorError> {
    if audio_bytes.len() < 8 {
        return Err(AuthorError::InvalidSpec(
            "audio payload too short (expected MP3 or RIFF WAV PCM)".to_owned(),
        ));
    }
    if audio_bytes.starts_with(b"RIFF") && audio_bytes.len() >= 12 && &audio_bytes[8..12] == b"WAVE"
    {
        build_define_sound_from_wav(slot_id, char_id, audio_bytes)
    } else {
        build_define_sound_from_mp3(slot_id, char_id, audio_bytes)
    }
}

fn swf_rate_code_exact(hz: u32) -> Option<u8> {
    match hz {
        5512 | 5513 => Some(0),
        11025 => Some(1),
        22050 => Some(2),
        44100 => Some(3),
        _ => None,
    }
}

fn build_define_sound_from_wav(
    slot_id: TagSlotId,
    char_id: CharacterId,
    wav: &[u8],
) -> Result<(TagSlot, EncodedSoundMeta), AuthorError> {
    let mut pos = 12usize;
    let mut fmt_info: Option<(u16, u16, u32, u16)> = None;
    let mut pcm_data: Option<&[u8]> = None;

    while pos + 8 <= wav.len() {
        let chunk_id = &wav[pos..pos + 4];
        let chunk_len =
            u32::from_le_bytes([wav[pos + 4], wav[pos + 5], wav[pos + 6], wav[pos + 7]]) as usize;
        let body_start = pos + 8;
        let body_end = body_start.saturating_add(chunk_len).min(wav.len());
        let body = &wav[body_start..body_end];
        if chunk_id == b"fmt " && body.len() >= 16 {
            let audio_fmt = u16::from_le_bytes([body[0], body[1]]);
            let channels = u16::from_le_bytes([body[2], body[3]]);
            let sample_rate = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
            let bits_per_sample = u16::from_le_bytes([body[14], body[15]]);
            fmt_info = Some((audio_fmt, channels, sample_rate, bits_per_sample));
        } else if chunk_id == b"data" {
            pcm_data = Some(body);
        }
        let padded = chunk_len.saturating_add(chunk_len & 1);
        pos = body_start.saturating_add(padded);
    }

    let Some((audio_fmt, channels, src_rate, bits_per_sample)) = fmt_info else {
        return Err(AuthorError::InvalidSpec(
            "WAV missing valid `fmt ` chunk".to_owned(),
        ));
    };
    if audio_fmt != 1 {
        return Err(AuthorError::InvalidSpec(format!(
            "unsupported WAV format code {audio_fmt} (expected uncompressed PCM = 1)"
        )));
    }
    if !matches!(channels, 1 | 2) {
        return Err(AuthorError::InvalidSpec(format!(
            "unsupported WAV channel count {channels} (expected 1 or 2)"
        )));
    }
    if !matches!(bits_per_sample, 8 | 16) {
        return Err(AuthorError::InvalidSpec(format!(
            "unsupported WAV bit depth {bits_per_sample} (expected 8 or 16)"
        )));
    }
    let Some(raw_pcm) = pcm_data else {
        return Err(AuthorError::InvalidSpec(
            "WAV missing `data` chunk".to_owned(),
        ));
    };
    if src_rate == 0 {
        return Err(AuthorError::InvalidSpec(
            "WAV sample_rate cannot be 0".to_owned(),
        ));
    }

    let is_stereo = channels == 2;
    let frame_bytes = usize::from(channels) * usize::from(bits_per_sample / 8);
    let src_frames = raw_pcm.len() / frame_bytes;
    if src_frames == 0 {
        return Err(AuthorError::InvalidSpec(
            "WAV `data` chunk contains 0 audio sample frames".to_owned(),
        ));
    }

    if let Some(rate_code) = swf_rate_code_exact(src_rate) {
        let is_16bit = bits_per_sample == 16;
        let sample_count = u32::try_from(src_frames)
            .map_err(|_| AuthorError::InvalidSpec("WAV sample count exceeds u32".to_owned()))?;
        let flags = (3u8 << 4)
            | (rate_code << 2)
            | (u8::from(is_16bit) << 1)
            | u8::from(is_stereo);
        let valid_bytes = &raw_pcm[..src_frames * frame_bytes];
        let mut payload = Vec::with_capacity(7 + valid_bytes.len());
        payload.extend_from_slice(&char_id.0.to_le_bytes());
        payload.push(flags);
        payload.extend_from_slice(&sample_count.to_le_bytes());
        payload.extend_from_slice(valid_bytes);
        let slot = TagSlot::new_opaque(
            slot_id,
            tag_code::DEFINE_SOUND,
            payload,
            HeaderEncoding::ForcedLong,
        );
        return Ok((
            slot,
            EncodedSoundMeta {
                format_code: 3,
                sample_rate_hz: src_rate,
                is_16bit,
                is_stereo,
                sample_count,
            },
        ));
    }

    // Resample non-SWF PCM rate (e.g., 8000 / 16000 / 24000 / 32000 / 48000 Hz) to nearest SWF rate
    // in 16-bit signed little-endian PCM (`SoundFormat = 3`).
    let (dst_rate, rate_code) = if src_rate <= 8000 {
        (11025u32, 1u8)
    } else if src_rate <= 22050 {
        (22050u32, 2u8)
    } else {
        (44100u32, 3u8)
    };
    let dst_frames = (((src_frames as u64) * u64::from(dst_rate)) / u64::from(src_rate)).max(1)
        as usize;
    let sample_count = u32::try_from(dst_frames)
        .map_err(|_| AuthorError::InvalidSpec("resampled WAV sample count exceeds u32".to_owned()))?;

    let read_i16 = |frame_idx: usize, ch: usize| -> f32 {
        let base = frame_idx * frame_bytes + ch * usize::from(bits_per_sample / 8);
        if bits_per_sample == 16 {
            f32::from(i16::from_le_bytes([raw_pcm[base], raw_pcm[base + 1]]))
        } else {
            (f32::from(raw_pcm[base]) - 128.0) * 256.0
        }
    };

    let ch_count = usize::from(channels);
    let mut payload = Vec::with_capacity(7 + dst_frames * ch_count * 2);
    let flags = (3u8 << 4) | (rate_code << 2) | (1u8 << 1) | u8::from(is_stereo);
    payload.extend_from_slice(&char_id.0.to_le_bytes());
    payload.push(flags);
    payload.extend_from_slice(&sample_count.to_le_bytes());

    let ratio = (src_rate as f64) / (dst_rate as f64);
    for df in 0..dst_frames {
        let src_pos = (df as f64) * ratio;
        let idx0 = (src_pos.floor() as usize).min(src_frames - 1);
        let idx1 = (idx0 + 1).min(src_frames - 1);
        let frac = (src_pos - (idx0 as f64)) as f32;
        for ch in 0..ch_count {
            let s0 = read_i16(idx0, ch);
            let s1 = read_i16(idx1, ch);
            let interp = (s0 + (s1 - s0) * frac)
                .round()
                .clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16;
            payload.extend_from_slice(&interp.to_le_bytes());
        }
    }

    let slot = TagSlot::new_opaque(
        slot_id,
        tag_code::DEFINE_SOUND,
        payload,
        HeaderEncoding::ForcedLong,
    );
    Ok((
        slot,
        EncodedSoundMeta {
            format_code: 3,
            sample_rate_hz: dst_rate,
            is_16bit: true,
            is_stereo,
            sample_count,
        },
    ))
}

fn build_define_sound_from_mp3(
    slot_id: TagSlotId,
    char_id: CharacterId,
    mp3: &[u8],
) -> Result<(TagSlot, EncodedSoundMeta), AuthorError> {
    let mut start = 0usize;
    if mp3.len() >= 10 && &mp3[0..3] == b"ID3" {
        let sz = ((u32::from(mp3[6] & 0x7F)) << 21)
            | ((u32::from(mp3[7] & 0x7F)) << 14)
            | ((u32::from(mp3[8] & 0x7F)) << 7)
            | u32::from(mp3[9] & 0x7F);
        let footer = if (mp3[5] & 0x10) != 0 { 10usize } else { 0usize };
        start = (10 + sz as usize + footer).min(mp3.len());
    }
    let mut end = mp3.len();
    if end >= start + 128 && &mp3[end - 128..end - 125] == b"TAG" {
        end -= 128;
    }

    let stream = &mp3[start..end];
    let mut pos = 0usize;
    let mut first_frame_pos: Option<usize> = None;
    let mut sample_rate_hz = 0u32;
    let mut is_stereo = false;
    let mut total_samples = 0u64;

    while pos + 4 <= stream.len() {
        if stream[pos] == 0xFF && (stream[pos + 1] & 0xE0) == 0xE0 {
            if let Some((frame_len, sr, stereo, samples_per_frame)) =
                parse_mp3_frame_header([stream[pos], stream[pos + 1], stream[pos + 2], stream[pos + 3]])
            {
                if pos + frame_len <= stream.len() {
                    if first_frame_pos.is_none() {
                        first_frame_pos = Some(pos);
                        sample_rate_hz = sr;
                        is_stereo = stereo;
                    }
                    total_samples += u64::from(samples_per_frame);
                    pos += frame_len;
                    continue;
                }
            }
        }
        pos += 1;
    }

    let Some(first_off) = first_frame_pos else {
        return Err(AuthorError::InvalidSpec(
            "unrecognized audio format: neither valid RIFF WAV PCM nor MPEG Layer III (MP3)"
                .to_owned(),
        ));
    };
    let Some(rate_code) = swf_rate_code_exact(sample_rate_hz) else {
        return Err(AuthorError::InvalidSpec(format!(
            "MP3 sample rate {sample_rate_hz} Hz is unsupported by SWF DefineSound (expected 11025, 22050, or 44100 Hz; use WAV for automatic resampling)"
        )));
    };
    let sample_count = u32::try_from(total_samples.max(1))
        .map_err(|_| AuthorError::InvalidSpec("MP3 sample count exceeds u32".to_owned()))?;
    let clean_frames = &stream[first_off..];
    let flags = (2u8 << 4) | (rate_code << 2) | (1u8 << 1) | u8::from(is_stereo);
    let mut payload = Vec::with_capacity(9 + clean_frames.len());
    payload.extend_from_slice(&char_id.0.to_le_bytes());
    payload.push(flags);
    payload.extend_from_slice(&sample_count.to_le_bytes());
    payload.extend_from_slice(&0i16.to_le_bytes()); // SeekSamples = 0
    payload.extend_from_slice(clean_frames);

    let slot = TagSlot::new_opaque(
        slot_id,
        tag_code::DEFINE_SOUND,
        payload,
        HeaderEncoding::ForcedLong,
    );
    Ok((
        slot,
        EncodedSoundMeta {
            format_code: 2,
            sample_rate_hz,
            is_16bit: true,
            is_stereo,
            sample_count,
        },
    ))
}

fn parse_mp3_frame_header(hdr: [u8; 4]) -> Option<(usize, u32, bool, u32)> {
    let ver = (hdr[1] >> 3) & 0x03; // 0 = MPEG2.5, 2 = MPEG2, 3 = MPEG1
    let layer = (hdr[1] >> 1) & 0x03; // 1 = Layer III
    if ver == 1 || layer != 1 {
        return None;
    }
    let br_idx = usize::from((hdr[2] >> 4) & 0x0F);
    let sr_idx = usize::from((hdr[2] >> 2) & 0x03);
    let padding = usize::from((hdr[2] >> 1) & 0x01);
    let channel_mode = (hdr[3] >> 6) & 0x03;
    if br_idx == 0 || br_idx == 15 || sr_idx == 3 {
        return None;
    }

    const BR_V1_L3: [u32; 16] = [
        0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 0,
    ];
    const BR_V2_L3: [u32; 16] = [
        0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 0,
    ];
    let (bitrate_kbps, sample_rate, samples_per_frame, coeff) = match ver {
        3 => (
            BR_V1_L3[br_idx],
            [44100u32, 48000, 32000][sr_idx],
            1152u32,
            144usize,
        ),
        2 => (
            BR_V2_L3[br_idx],
            [22050u32, 24000, 16000][sr_idx],
            576u32,
            72usize,
        ),
        0 => (
            BR_V2_L3[br_idx],
            [11025u32, 12000, 8000][sr_idx],
            576u32,
            72usize,
        ),
        _ => return None,
    };
    if bitrate_kbps == 0 || sample_rate == 0 {
        return None;
    }
    let frame_len = (coeff * (bitrate_kbps as usize) * 1000) / (sample_rate as usize) + padding;
    if frame_len < 4 {
        return None;
    }
    let is_stereo = channel_mode != 3; // 3 = Mono
    Some((frame_len, sample_rate, is_stereo, samples_per_frame))
}
