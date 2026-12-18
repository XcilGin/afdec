//! `MovieBuilder`: constructs brand-new, 100% spec-compliant AVM1 or AVM2 SWF movies
//! and [`WorkspaceGraph`]s from scratch without Flex SDK or `ffdec_lib`.

use crate::error::AuthorError;
use afdec_avm1::{compile_as2_program, parse_as2_program, As2Program, CompileOptions};
use afdec_avm2::codec::{emit_abc, AbcEmitOptions};
use afdec_avm2::compile::typecheck::check_compilation_unit;
use afdec_avm2::op::{encode_ops, Avm2Op};
use afdec_avm2::{
    compile_parsed_unit_with_options, inspect_class_binding, parse_compilation_unit, verify_abc,
    verify_and_autofill_body, AbcFileSnapshot, Avm2CompileOptions, CompilationUnit,
    MethodBodySlot, MethodCodeStorage, MethodFlags, MethodInfo, ScriptInfo, TopLevelDecl, TypeRef,
};
use afdec_core::{
    AbcId, AfdecUri, As2Target, CharacterId, Diagnostic, MovieId, Rect, Rgb, TagSlotId, Twips,
    VerifyReport, WorkspaceId,
};
use afdec_graph::{MovieSnapshot, WorkspaceGraph};
use afdec_swf::tag::{AssetExport, DoAbc2Tag, FileAttributesTag, SymbolClassTag};
use afdec_swf::{
    emit_swf, verify_container, CharacterIdAllocator, Compression, EmitOptions, PayloadSlice,
    RawSwfBuffer, SwfContainer, SwfHeader, SwfString, TagSlot, TypedTag,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Target ActionScript VM for from-scratch authoring and patch compilation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AuthorVmKind {
    Avm1,
    #[default]
    Avm2,
}

/// SWF compression codec selection for authored and compiled SWF outputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AuthorCompression {
    None,
    #[default]
    Zlib,
    Lzma,
}

impl AuthorCompression {
    #[inline]
    pub const fn to_swf(self) -> Compression {
        match self {
            Self::None => Compression::None,
            Self::Zlib => Compression::Zlib,
            Self::Lzma => Compression::Lzma,
        }
    }
}

/// Optional source file seeded during from-scratch SWF authoring.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct AuthorSourceUnit {
    pub virtual_path: String,
    pub source: String,
}

/// Specification for constructing a brand-new SWF movie from scratch via [`MovieBuilder`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MovieBuildSpec {
    #[serde(default = "default_alias")]
    pub alias: String,
    #[serde(default)]
    pub vm: AuthorVmKind,
    #[serde(default = "default_swf_version_avm2")]
    pub swf_version: u8,
    #[serde(default)]
    pub compression: AuthorCompression,
    #[serde(default = "default_width_px")]
    pub width_px: f64,
    #[serde(default = "default_height_px")]
    pub height_px: f64,
    #[serde(default = "default_fps")]
    pub fps: f64,
    #[serde(default = "default_frame_count")]
    pub frame_count: u16,
    #[serde(default = "default_bg_color")]
    pub bg_color: Rgb,
    #[serde(default = "default_true")]
    pub use_network: bool,
    /// Optional AVM2 root document class (`SymbolClass(0 -> document_class)`).
    /// Auto-synthesizes a minimal `MovieClip` subclass when not already declared in `initial_sources`.
    #[serde(default)]
    pub document_class: Option<String>,
    /// Optional initial `Afdec-AS3` (for AVM2) or `Afdec-AS2` (for AVM1) source units.
    #[serde(default)]
    pub initial_sources: Vec<AuthorSourceUnit>,
}

fn default_alias() -> String {
    "main".to_owned()
}
fn default_swf_version_avm2() -> u8 {
    14
}
fn default_width_px() -> f64 {
    800.0
}
fn default_height_px() -> f64 {
    600.0
}
fn default_fps() -> f64 {
    60.0
}
fn default_frame_count() -> u16 {
    1
}
fn default_bg_color() -> Rgb {
    Rgb::new(0xFF, 0xFF, 0xFF)
}
fn default_true() -> bool {
    true
}

impl Default for MovieBuildSpec {
    fn default() -> Self {
        Self {
            alias: default_alias(),
            vm: AuthorVmKind::Avm2,
            swf_version: default_swf_version_avm2(),
            compression: AuthorCompression::Zlib,
            width_px: default_width_px(),
            height_px: default_height_px(),
            fps: default_fps(),
            frame_count: default_frame_count(),
            bg_color: default_bg_color(),
            use_network: true,
            document_class: None,
            initial_sources: Vec::new(),
        }
    }
}

impl MovieBuildSpec {
    /// Creates a default AVM2 SWF 14 spec with the given stage dimensions and frame rate.
    pub fn avm2(width_px: f64, height_px: f64, fps: f64) -> Self {
        Self {
            vm: AuthorVmKind::Avm2,
            swf_version: 14,
            width_px,
            height_px,
            fps,
            ..Self::default()
        }
    }

    /// Creates a default AVM1 SWF 8 spec with the given stage dimensions and frame rate.
    pub fn avm1(width_px: f64, height_px: f64, fps: f64) -> Self {
        Self {
            vm: AuthorVmKind::Avm1,
            swf_version: 8,
            width_px,
            height_px,
            fps,
            ..Self::default()
        }
    }
}

/// Native from-scratch SWF builder producing verified SWF bytes, [`MovieSnapshot`]s, and
/// [`WorkspaceGraph`]s.
pub struct MovieBuilder;

impl MovieBuilder {
    /// Builds and verifies a brand-new SWF binary buffer from `spec`.
    pub fn build_swf_bytes(spec: &MovieBuildSpec) -> Result<Vec<u8>, AuthorError> {
        validate_spec(spec)?;

        let frame_count = spec.frame_count.max(1);
        let frame_size = Rect::new(
            Twips(0),
            Twips::from_px_f64(spec.width_px),
            Twips(0),
            Twips::from_px_f64(spec.height_px),
        );
        let mut header = SwfHeader {
            compression: spec.compression.to_swf(),
            version: spec.swf_version,
            frame_size,
            raw_frame_size_span: None,
            frame_rate_fixed8: 0,
            frame_count,
            dirty: true,
        };
        header.set_fps(spec.fps as f32);

        let mut tags: Vec<TagSlot> = Vec::with_capacity(8 + frame_count as usize);
        let mut next_slot = 1u32;
        let mut alloc_slot = || {
            let id = TagSlotId(next_slot);
            next_slot += 1;
            id
        };

        // Slot 0: FileAttributes(69) mandatory for SWF >= 8 and all AVM2 movies
        if spec.swf_version >= 8 || spec.vm == AuthorVmKind::Avm2 {
            tags.push(TagSlot::new_parsed(
                alloc_slot(),
                TypedTag::FileAttributes(FileAttributesTag {
                    action_script_3: spec.vm == AuthorVmKind::Avm2,
                    use_network: spec.use_network,
                    ..FileAttributesTag::default()
                }),
            ));
        }

        // SetBackgroundColor(9)
        tags.push(TagSlot::new_parsed(
            alloc_slot(),
            TypedTag::SetBackgroundColor(spec.bg_color),
        ));

        match spec.vm {
            AuthorVmKind::Avm2 => {
                let abc_slot_id = alloc_slot();
                let mut abc = AbcFileSnapshot::new_empty(AbcId(0), abc_slot_id, "frame1");

                // Parse all initial sources once, auto-synthesize `document_class` stub if not
                // defined in user sources, and topologically sort units so intra-SWF base classes
                // & interfaces always compile (and execute `sinit`) before subclasses!
                let mut raw_units: Vec<CompilationUnit> =
                    Vec::with_capacity(spec.initial_sources.len() + 1);
                for u in &spec.initial_sources {
                    raw_units.push(parse_compilation_unit(&u.source)?);
                }

                if let Some(ref doc_cls) = spec.document_class {
                    let trimmed = doc_cls.trim();
                    if !trimmed.is_empty() && !units_contain_qname(&raw_units, trimmed) {
                        let stub = synthesize_document_class_source(trimmed)?;
                        raw_units.push(parse_compilation_unit(&stub)?);
                    }
                }

                let sorted_units = sort_compilation_units_topologically(raw_units)?;
                for unit in &sorted_units {
                    compile_parsed_unit_with_options(
                        &mut abc,
                        unit,
                        None,
                        &spec.alias,
                        Avm2CompileOptions::default(),
                    )?;
                }

                // Strict domain check across all units once every class is registered in `abc`
                for unit in &sorted_units {
                    let pkg_uri = unit
                        .package
                        .name
                        .as_ref()
                        .map(|s| s.as_str().to_owned())
                        .unwrap_or_default();
                    check_compilation_unit(&abc, unit, &pkg_uri, None, 0)?;
                }

                // Enforce Flash Player 32 `SymbolClass(0)` root document_class contract (`Error #2023`):
                // Root stage class MUST be a concrete 0-arg constructible subclass of `flash.display.Sprite`.
                if let Some(ref doc_cls) = spec.document_class {
                    let trimmed = doc_cls.trim();
                    if !trimmed.is_empty() {
                        validate_root_document_class(&abc, trimmed, &spec.alias)?;
                    }
                }

                // Enforce avmplus `script_count >= 1` invariant for blank AVM2 movies
                if abc.scripts.is_empty() {
                    synthesize_empty_script(&mut abc, &spec.alias)?;
                }

                // Mandatory avmplus static verification before emitting ABC
                let abc_report = verify_abc(&abc, None, &spec.alias);
                if !abc_report.ok {
                    return Err(AuthorError::VerificationFailed { report: abc_report });
                }

                let (abc_bytes, _) = emit_abc(&abc, &AbcEmitOptions { compact_pools: true })?;
                let has_doc_cls = spec
                    .document_class
                    .as_deref()
                    .is_some_and(|s| !s.trim().is_empty());
                let do_abc_flags = if has_doc_cls { 1 } else { 0 };
                tags.push(TagSlot::new_parsed(
                    abc_slot_id,
                    TypedTag::DoAbc2(DoAbc2Tag {
                        flags: do_abc_flags,
                        name: SwfString::from_utf8("frame1"),
                        abc_data: PayloadSlice::from_owned(abc_bytes),
                    }),
                ));

                if let Some(ref doc_cls) = spec.document_class {
                    let trimmed = doc_cls.trim();
                    if !trimmed.is_empty() {
                        tags.push(TagSlot::new_parsed(
                            alloc_slot(),
                            TypedTag::SymbolClass(SymbolClassTag {
                                symbols: vec![AssetExport {
                                    id: CharacterId::STAGE,
                                    name: SwfString::from_utf8(trimmed),
                                }],
                            }),
                        ));
                    }
                }
            }
            AuthorVmKind::Avm1 => {
                if !spec.initial_sources.is_empty() {
                    let opts = CompileOptions {
                        swf_version: spec.swf_version,
                        use_constant_pool: spec.swf_version >= 5,
                        deobfuscate: false,
                    };
                    let uri = AfdecUri::as2(
                        &spec.alias,
                        As2Target::RootFrameAction {
                            frame: 1,
                            action_index: 0,
                        },
                    );
                    let mut combined_items = Vec::new();
                    for src in &spec.initial_sources {
                        let prog = parse_as2_program(&src.source)?;
                        combined_items.extend(prog.items);
                    }
                    let combined_prog = As2Program {
                        items: combined_items,
                    };
                    let compiled = compile_as2_program(&combined_prog, opts, &uri)?;
                    tags.push(TagSlot::new_parsed(
                        alloc_slot(),
                        TypedTag::DoAction(PayloadSlice::from_owned(compiled.bytes)),
                    ));
                }
            }
        }

        for _ in 0..frame_count {
            tags.push(TagSlot::new_parsed(alloc_slot(), TypedTag::ShowFrame));
        }
        tags.push(TagSlot::new_parsed(alloc_slot(), TypedTag::End));

        let container = SwfContainer {
            header,
            raw: RawSwfBuffer::new(Vec::new()),
            tags,
            cluster_constraints: Vec::new(),
            trailing_bytes: None,
            allocator: CharacterIdAllocator::new(),
        };

        let container_report = verify_container(&container, &spec.alias);
        if !container_report.ok {
            return Err(AuthorError::VerificationFailed {
                report: container_report,
            });
        }

        let (bytes, _) = emit_swf(
            &container,
            &EmitOptions {
                target_compression: Some(spec.compression.to_swf()),
                preserve_trailing_bytes: false,
                ..EmitOptions::default()
            },
        )?;
        Ok(bytes)
    }

    /// Builds a baseline-clean [`MovieSnapshot`] ready for immediate mutation and differential saving.
    pub fn build_movie(
        movie_id: MovieId,
        spec: &MovieBuildSpec,
    ) -> Result<MovieSnapshot, AuthorError> {
        let bytes = Self::build_swf_bytes(spec)?;
        let rel_path = format!("{}.swf", spec.alias);
        Ok(MovieSnapshot::from_swf_bytes(
            movie_id,
            spec.alias.clone(),
            Some(rel_path),
            &bytes,
        )?)
    }

    /// Builds a complete single-movie [`WorkspaceGraph`] from `spec`.
    pub fn build_workspace(
        workspace_id: WorkspaceId,
        spec: &MovieBuildSpec,
    ) -> Result<WorkspaceGraph, AuthorError> {
        let movie = Self::build_movie(MovieId(0), spec)?;
        Ok(WorkspaceGraph::from_movies(workspace_id, None, vec![movie]))
    }
}

// ============================================================================
// Internal Helpers
// ============================================================================

fn validate_spec(spec: &MovieBuildSpec) -> Result<(), AuthorError> {
    if spec.alias.trim().is_empty()
        || spec
            .alias
            .chars()
            .any(|c| matches!(c, '/' | '\\' | '#' | '?' | ':' | ' '))
    {
        return Err(AuthorError::InvalidSpec(format!(
            "invalid movie alias `{}`",
            spec.alias
        )));
    }
    if !(spec.width_px.is_finite() && spec.width_px > 0.0 && spec.width_px <= 16384.0) {
        return Err(AuthorError::InvalidSpec(format!(
            "width_px must be in (0, 16384], got {}",
            spec.width_px
        )));
    }
    if !(spec.height_px.is_finite() && spec.height_px > 0.0 && spec.height_px <= 16384.0) {
        return Err(AuthorError::InvalidSpec(format!(
            "height_px must be in (0, 16384], got {}",
            spec.height_px
        )));
    }
    if !(spec.fps.is_finite() && spec.fps > 0.0 && spec.fps <= 240.0) {
        return Err(AuthorError::InvalidSpec(format!(
            "fps must be in (0, 240], got {}",
            spec.fps
        )));
    }
    match spec.vm {
        AuthorVmKind::Avm2 => {
            if spec.swf_version < 9 {
                return Err(AuthorError::InvalidSpec(format!(
                    "AVM2 requires swf_version >= 9, got {}",
                    spec.swf_version
                )));
            }
        }
        AuthorVmKind::Avm1 => {
            if spec.swf_version < 4 {
                return Err(AuthorError::InvalidSpec(format!(
                    "AVM1 requires swf_version >= 4, got {}",
                    spec.swf_version
                )));
            }
            if spec
                .document_class
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty())
            {
                return Err(AuthorError::InvalidSpec(
                    "document_class is only valid for AVM2 movies".to_owned(),
                ));
            }
        }
    }
    Ok(())
}

pub(crate) fn abc_contains_qname(abc: &AbcFileSnapshot, qname: &str) -> bool {
    let normalized = qname.trim().replace("::", ".");
    for inst in &abc.instances {
        let (ns_uri, name, _) = afdec_avm2::lift::extract_qname_parts(abc, inst.name);
        let full = if ns_uri.is_empty() {
            name.as_str().to_owned()
        } else {
            format!("{ns_uri}.{name}")
        };
        if full == normalized {
            return true;
        }
    }
    false
}

fn units_contain_qname(units: &[CompilationUnit], qname: &str) -> bool {
    let normalized = qname.trim().replace("::", ".");
    for u in units {
        let pkg = u
            .package
            .name
            .as_ref()
            .map(|s| s.as_str())
            .unwrap_or("");
        for item in &u.package.items {
            let short_opt = match item {
                TopLevelDecl::Class(c) => Some(c.name.as_str()),
                TopLevelDecl::Interface(i) => Some(i.name.as_str()),
                _ => None,
            };
            if let Some(short) = short_opt {
                let full = if pkg.is_empty() {
                    short.to_owned()
                } else {
                    format!("{pkg}.{short}")
                };
                if full == normalized {
                    return true;
                }
            }
        }
    }
    false
}

fn validate_root_document_class(
    abc: &AbcFileSnapshot,
    doc_qname: &str,
    movie_alias: &str,
) -> Result<(), AuthorError> {
    let normalized = doc_qname.trim().replace("::", ".");
    let Some(insp) = inspect_class_binding(std::slice::from_ref(abc), &normalized, None) else {
        let diag = Diagnostic::error(
            "SWF_DANGLING_SYMBOL_CLASS",
            AfdecUri::stage(movie_alias),
            format!("document_class `{normalized}` is not defined in movie ABC"),
        );
        return Err(AuthorError::VerificationFailed {
            report: VerifyReport::from_diagnostics(1, 0, vec![diag]),
        });
    };
    if insp.is_interface {
        let diag = Diagnostic::error(
            "SWF_INVALID_DOCUMENT_CLASS",
            AfdecUri::stage(movie_alias),
            format!(
                "document_class `{normalized}` is an interface and cannot link to root SymbolClass(0) (Flash Player Error #2023)"
            ),
        )
        .with_fix_hint("Use a concrete class extending `flash.display.Sprite` or `flash.display.MovieClip`.");
        return Err(AuthorError::VerificationFailed {
            report: VerifyReport::from_diagnostics(1, 0, vec![diag]),
        });
    }
    if insp.ctor_min_args > 0 {
        let diag = Diagnostic::error(
            "SWF_INVALID_DOCUMENT_CLASS",
            AfdecUri::stage(movie_alias),
            format!(
                "document_class `{normalized}` constructor requires {} argument(s), but Flash Player constructs root SymbolClass(0) with 0 arguments (Error #1063)",
                insp.ctor_min_args
            ),
        )
        .with_fix_hint("Give the document_class constructor 0 required parameters (or default values).");
        return Err(AuthorError::VerificationFailed {
            report: VerifyReport::from_diagnostics(1, 0, vec![diag]),
        });
    }
    if insp.chain_complete_to_object && !insp.inherits_sprite {
        let diag = Diagnostic::error(
            "SWF_INVALID_DOCUMENT_CLASS",
            AfdecUri::stage(movie_alias),
            format!(
                "document_class `{normalized}` must inherit from `flash.display.Sprite` (or `MovieClip`) to link to root SymbolClass(0) (Flash Player Error #2023)"
            ),
        )
        .with_fix_hint("Change `document_class` to extend `flash.display.Sprite` or `flash.display.MovieClip`.");
        return Err(AuthorError::VerificationFailed {
            report: VerifyReport::from_diagnostics(1, 0, vec![diag]),
        });
    }
    Ok(())
}

/// Topologically orders multi-file [`CompilationUnit`]s so intra-batch base classes & interfaces
/// always compile (and execute `ScriptInfo.init` / `newclass`) before their subclasses, preserving
/// input declaration order as tie-breaker and rejecting circular intra-batch inheritance.
pub(crate) fn sort_compilation_units_topologically(
    units: Vec<CompilationUnit>,
) -> Result<Vec<CompilationUnit>, AuthorError> {
    let n = units.len();
    if n <= 1 {
        return Ok(units);
    }

    let mut qname_to_unit: rustc_hash::FxHashMap<String, usize> =
        rustc_hash::FxHashMap::default();
    let mut short_to_units: rustc_hash::FxHashMap<String, Vec<(String, usize)>> =
        rustc_hash::FxHashMap::default();

    for (idx, u) in units.iter().enumerate() {
        let pkg = u
            .package
            .name
            .as_ref()
            .map(|s| s.as_str())
            .unwrap_or("");
        for (is_pkg, item) in u
            .package
            .items
            .iter()
            .map(|it| (true, it))
            .chain(u.out_of_package_items.iter().map(|it| (false, it)))
        {
            let short_opt = match item {
                TopLevelDecl::Class(c) => Some(c.name.as_str()),
                TopLevelDecl::Interface(i) => Some(i.name.as_str()),
                _ => None,
            };
            if let Some(short) = short_opt {
                let effective_pkg = if is_pkg { pkg } else { "" };
                let full = if effective_pkg.is_empty() {
                    short.to_owned()
                } else {
                    format!("{effective_pkg}.{short}")
                };
                qname_to_unit.entry(full.clone()).or_insert(idx);
                short_to_units
                    .entry(short.to_owned())
                    .or_default()
                    .push((full, idx));
            }
        }
    }

    let mut deps: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (idx, u) in units.iter().enumerate() {
        let pkg = u
            .package
            .name
            .as_ref()
            .map(|s| s.as_str())
            .unwrap_or("");
        let mut explicit_imports: Vec<String> = Vec::new();
        let mut wildcard_pkgs: Vec<String> = Vec::new();
        for imp in &u.package.imports {
            if imp.wildcard {
                wildcard_pkgs.push(imp.package_uri());
            } else {
                let full = imp
                    .path
                    .iter()
                    .map(|p| p.as_str())
                    .collect::<Vec<_>>()
                    .join(".");
                if !full.is_empty() {
                    explicit_imports.push(full);
                }
            }
        }

        let mut base_refs: Vec<&TypeRef> = Vec::new();
        for item in u.package.items.iter().chain(u.out_of_package_items.iter()) {
            match item {
                TopLevelDecl::Class(c) => {
                    if let Some(ref sup) = c.super_name {
                        base_refs.push(sup);
                    }
                    for intf in &c.interfaces {
                        base_refs.push(intf);
                    }
                }
                TopLevelDecl::Interface(ifc) => {
                    for ext in &ifc.extends {
                        base_refs.push(ext);
                    }
                }
                _ => {}
            }
        }

        for tref in base_refs {
            let TypeRef::Named { parts, .. } = tref else {
                continue;
            };
            let target_unit = if parts.len() >= 2 {
                let full = parts
                    .iter()
                    .map(|id| id.as_str())
                    .collect::<Vec<_>>()
                    .join(".");
                qname_to_unit.get(&full).copied()
            } else if let Some(single) = parts.first().map(|id| id.as_str()) {
                let same_pkg = if pkg.is_empty() {
                    single.to_owned()
                } else {
                    format!("{pkg}.{single}")
                };
                if let Some(&uid) = qname_to_unit.get(&same_pkg) {
                    Some(uid)
                } else if let Some(imp) = explicit_imports.iter().find(|imp| {
                    imp.rsplit('.').next() == Some(single) && qname_to_unit.contains_key(imp.as_str())
                }) {
                    qname_to_unit.get(imp.as_str()).copied()
                } else if let Some(uid) = wildcard_pkgs.iter().find_map(|wp| {
                    let cand = if wp.is_empty() {
                        single.to_owned()
                    } else {
                        format!("{wp}.{single}")
                    };
                    qname_to_unit.get(&cand).copied()
                }) {
                    Some(uid)
                } else if let Some(cands) = short_to_units.get(single) {
                    (cands.len() == 1).then(|| cands[0].1)
                } else {
                    None
                }
            } else {
                None
            };

            if let Some(dep_uid) = target_unit {
                if dep_uid != idx && !deps[idx].contains(&dep_uid) {
                    deps[idx].push(dep_uid);
                }
            }
        }
    }

    // Fast path: already topologically ordered in input order `0..n`
    let already_ordered = deps
        .iter()
        .enumerate()
        .all(|(i, ds)| ds.iter().all(|&d| d < i));
    if already_ordered {
        return Ok(units);
    }

    // Deterministic DFS post-order preserving input index order
    let mut state = vec![0u8; n]; // 0 = unvisited, 1 = visiting, 2 = done
    let mut order = Vec::with_capacity(n);

    fn visit(
        u: usize,
        deps: &[Vec<usize>],
        state: &mut [u8],
        order: &mut Vec<usize>,
    ) -> Result<(), AuthorError> {
        state[u] = 1;
        for &d in &deps[u] {
            if state[d] == 1 {
                return Err(AuthorError::InvalidSpec(
                    "circular class/interface inheritance across source units".to_owned(),
                ));
            }
            if state[d] == 0 {
                visit(d, deps, state, order)?;
            }
        }
        state[u] = 2;
        order.push(u);
        Ok(())
    }

    for i in 0..n {
        if state[i] == 0 {
            visit(i, &deps, &mut state, &mut order)?;
        }
    }

    let mut slots: Vec<Option<CompilationUnit>> = units.into_iter().map(Some).collect();
    let mut sorted = Vec::with_capacity(n);
    for idx in order {
        if let Some(u) = slots[idx].take() {
            sorted.push(u);
        }
    }
    Ok(sorted)
}

fn synthesize_document_class_source(qname: &str) -> Result<String, AuthorError> {
    let (pkg, cls) = match qname.rsplit_once('.') {
        Some((p, c)) => (p.trim(), c.trim()),
        None => ("", qname.trim()),
    };
    if cls.is_empty()
        || !cls
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '$')
    {
        return Err(AuthorError::InvalidSpec(format!(
            "invalid document_class identifier `{qname}`"
        )));
    }
    Ok(format!(
        "package {pkg} {{\n    import flash.display.MovieClip;\n    public class {cls} extends MovieClip {{\n        public function {cls}() {{\n            super();\n        }}\n    }}\n}}\n"
    ))
}

/// Synthesizes 1 minimal valid `ScriptInfo` (`[GetLocal0, PushScope, ReturnVoid]`) so blank
/// AVM2 `DoABC2` tags always satisfy `avmplus::AbcParser`'s `script_count >= 1` requirement.
pub(crate) fn synthesize_empty_script(
    abc: &mut AbcFileSnapshot,
    movie_alias: &str,
) -> Result<(), AuthorError> {
    let sinit_idx = abc.methods.len() as u32;
    abc.methods.push(Arc::new(MethodInfo {
        param_types: Vec::new(),
        return_type: 0,
        name: 0,
        flags: MethodFlags::empty(),
        options: None,
        param_names: None,
    }));
    abc.scripts.push(Arc::new(ScriptInfo {
        init: sinit_idx,
        traits: Vec::new(),
    }));
    let code = encode_ops(&[Avm2Op::GetLocal0, Avm2Op::PushScope, Avm2Op::ReturnVoid])?;
    let mut body = MethodBodySlot {
        method_idx: sinit_idx,
        max_stack: 0,
        local_count: 0,
        init_scope_depth: 1,
        max_scope_depth: 1,
        code: MethodCodeStorage::Compiled(Arc::from(code)),
        exceptions: Vec::new(),
        traits: Vec::new(),
        dirty: true,
    };
    let rep = verify_and_autofill_body(abc, &mut body, None, movie_alias);
    if !rep.ok {
        return Err(AuthorError::VerificationFailed { report: rep });
    }
    abc.bodies.push(Arc::new(body));
    abc.structure_dirty = true;
    Ok(())
}
