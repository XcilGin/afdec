//! `PatchCompiler`: millisecond standalone `Patch SWF` compiler mounting a host
//! [`WorkspaceGraph`]'s [`ApplicationDomainIndex`] + Flash Player built-in [`BuiltinCatalog`]
//! zero-copy as an external read-only type environment (`docs/spec/03` §4).

use crate::builder::{
    abc_contains_qname, sort_compilation_units_topologically, synthesize_empty_script,
    AuthorCompression, AuthorVmKind,
};
use crate::error::AuthorError;
use afdec_avm1::{compile_as2_program, parse_as2_program, As2Program, CompileOptions};
use afdec_avm2::codec::{emit_abc, AbcEmitOptions};
use afdec_avm2::compile::typecheck::check_compilation_unit;
use afdec_avm2::lift::extract_qname_parts;
use afdec_avm2::op::{decode_instructions, encode_ops, Avm2Op};
use afdec_avm2::{
    compile_parsed_unit_with_options, inspect_class_binding, parse_compilation_unit, verify_abc,
    verify_and_autofill_body, AbcFileSnapshot, Avm2CompileOptions, BuiltinCatalog,
    ClassHierarchyProvider, DialectError, ExternalMemberSig, MethodCodeStorage, ResolvedClassId,
    ResolvedPropertyLookup, TraitData, VerifierType,
};
use afdec_core::{
    AbcId, AfdecUri, As2Target, CharacterId, MovieId, Rect, Rgb, SourceSpan, TagSlotId, Twips,
    VerifyReport,
};
use afdec_graph::{ApplicationDomainIndex, WorkspaceGraph};
use afdec_swf::tag::{AssetExport, DoAbc2Tag, FileAttributesTag, SymbolClassTag};
use afdec_swf::{
    emit_swf, verify_container, CharacterIdAllocator, EmitOptions, PayloadSlice,
    RawSwfBuffer, SwfContainer, SwfHeader, SwfString, TagSlot, TypedTag,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

/// Single source file passed to [`PatchCompiler`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct PatchSourceFile {
    pub virtual_path: String,
    pub source: String,
}

/// Compilation request for [`PatchCompiler::compile_patch_swf`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct PatchCompileRequest {
    #[serde(default)]
    pub vm: AuthorVmKind,
    pub sources: Vec<PatchSourceFile>,
    /// Optional AVM2 entry class (`SymbolClass(0 -> entry_class)`) instantiated automatically
    /// when the host runs `Loader.loadBytes(patchBytes, loaderContext)`.
    #[serde(default)]
    pub entry_class: Option<String>,
    #[serde(default = "default_patch_swf_version")]
    pub swf_version: u8,
    #[serde(default)]
    pub compression: AuthorCompression,
    /// Optional host movie alias inside `host_workspace` when resolving ambiguous cross-SWF QNames.
    #[serde(default)]
    pub target_movie: Option<String>,
    /// Optional symbolic `DoABC2` name (defaults to `"afdec_patch"`).
    #[serde(default)]
    pub abc_name: Option<String>,
}

fn default_patch_swf_version() -> u8 {
    0
}

impl PatchCompileRequest {
    /// Convenience constructor for a single-file AVM2 `Patch SWF`.
    pub fn avm2_single(
        virtual_path: impl Into<String>,
        source: impl Into<String>,
        entry_class: Option<String>,
    ) -> Self {
        Self {
            vm: AuthorVmKind::Avm2,
            sources: vec![PatchSourceFile {
                virtual_path: virtual_path.into(),
                source: source.into(),
            }],
            entry_class,
            swf_version: 14,
            compression: AuthorCompression::Zlib,
            target_movie: None,
            abc_name: None,
        }
    }

    /// Convenience constructor for a single-file AVM1 `Patch SWF`.
    pub fn avm1_single(virtual_path: impl Into<String>, source: impl Into<String>) -> Self {
        Self {
            vm: AuthorVmKind::Avm1,
            sources: vec![PatchSourceFile {
                virtual_path: virtual_path.into(),
                source: source.into(),
            }],
            entry_class: None,
            swf_version: 8,
            compression: AuthorCompression::Zlib,
            target_movie: None,
            abc_name: None,
        }
    }
}

/// Verified compilation output from [`PatchCompiler::compile_patch_swf`].
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct PatchCompileOutput {
    /// Complete valid standalone `.swf` binary bytes ready for `Loader.loadBytes` or `loadMovie`.
    pub swf_bytes: Vec<u8>,
    pub vm: AuthorVmKind,
    pub entry_class: Option<String>,
    pub compiled_classes: Vec<String>,
    pub compiled_units: usize,
    pub verify_report: VerifyReport,
    /// Total compile + static verify + SWF emit duration in microseconds.
    pub compile_and_verify_us: u64,
    /// Total compile + static verify + SWF emit duration in milliseconds.
    pub compile_and_verify_ms: f64,
}

/// Zero-copy read-only `ClassHierarchyProvider` combining an optional host `ApplicationDomainIndex`
/// (with optional `preferred_movie` priority) and the `OnceLock`-cached Flash Player `BuiltinCatalog`.
pub struct PatchDomainEnv<'a> {
    host: Option<&'a ApplicationDomainIndex>,
    preferred_movie: Option<MovieId>,
    builtins: &'static BuiltinCatalog,
}

impl<'a> PatchDomainEnv<'a> {
    /// Borrows `host` zero-copy with zero heap allocation or map cloning.
    #[inline]
    pub fn new(host: Option<&'a ApplicationDomainIndex>, preferred_movie: Option<MovieId>) -> Self {
        Self {
            host,
            preferred_movie,
            builtins: BuiltinCatalog::global(),
        }
    }

    fn preferred_host_entry(&self, class_id: &ResolvedClassId) -> Option<&'a afdec_graph::DomainClassEntry> {
        let host = self.host?;
        if let Some(pref_mid) = self.preferred_movie {
            let qname = if class_id.ns_uri.is_empty() {
                class_id.name.as_ref().to_owned()
            } else {
                format!("{}.{}", class_id.ns_uri, class_id.name)
            };
            if let Some(e) = host.resolve_class_in_movie(&qname, pref_mid) {
                if e.movie_id == pref_mid {
                    return Some(e);
                }
            }
        }
        host.get_by_id(class_id)
    }
}

impl ClassHierarchyProvider for PatchDomainEnv<'_> {
    fn superclass_of(&self, class_id: &ResolvedClassId) -> Option<ResolvedClassId> {
        if let Some(e) = self.preferred_host_entry(class_id) {
            return e.superclass.clone();
        }
        if let Some(host) = self.host {
            if let Some(sup) = host.superclass_of(class_id) {
                return Some(sup);
            }
        }
        self.builtins
            .get_class(class_id)
            .and_then(|d| d.superclass.clone())
    }

    fn interfaces_of(&self, class_id: &ResolvedClassId) -> &[ResolvedClassId] {
        if let Some(e) = self.preferred_host_entry(class_id) {
            return &e.interfaces;
        }
        if let Some(host) = self.host {
            let ifaces = host.interfaces_of(class_id);
            if !ifaces.is_empty() {
                return ifaces;
            }
        }
        self.builtins
            .get_class(class_id)
            .map(|d| d.interfaces.as_slice())
            .unwrap_or(&[])
    }

    fn is_interface(&self, class_id: &ResolvedClassId) -> bool {
        if let Some(e) = self.preferred_host_entry(class_id) {
            return e.is_interface;
        }
        if let Some(host) = self.host {
            if host.is_interface(class_id) {
                return true;
            }
        }
        self.builtins
            .get_class(class_id)
            .is_some_and(|d| d.is_interface)
    }

    fn has_class(&self, class_id: &ResolvedClassId) -> bool {
        class_id.is_object()
            || self.host.is_some_and(|h| h.has_class(class_id))
            || self.builtins.has_class(class_id)
    }

    fn is_final_class(&self, class_id: &ResolvedClassId) -> bool {
        if let Some(e) = self.preferred_host_entry(class_id) {
            return e.is_final;
        }
        if let Some(host) = self.host {
            return host.is_final_class(class_id);
        }
        self.builtins
            .get_class(class_id)
            .is_some_and(|d| d.is_final)
    }

    fn is_dynamic_class(&self, class_id: &ResolvedClassId) -> bool {
        if let Some(e) = self.preferred_host_entry(class_id) {
            return e.is_dynamic;
        }
        if let Some(host) = self.host {
            return host.is_dynamic_class(class_id);
        }
        class_id.is_object()
            || self
                .builtins
                .get_class(class_id)
                .is_some_and(|d| d.is_dynamic)
    }

    fn has_complete_members(&self, class_id: &ResolvedClassId) -> bool {
        if self.preferred_host_entry(class_id).is_some() {
            return true;
        }
        if let Some(host) = self.host {
            return host.has_complete_members(class_id);
        }
        self.builtins
            .get_class(class_id)
            .is_some_and(|d| d.has_complete_members)
    }

    fn has_package(&self, pkg_uri: &str) -> bool {
        self.host.is_some_and(|h| h.has_package(pkg_uri)) || self.builtins.has_package(pkg_uri)
    }

    fn has_package_symbol(&self, pkg_uri: &str, sym_name: &str) -> bool {
        self.host
            .is_some_and(|h| h.has_package_symbol(pkg_uri, sym_name))
            || self.builtins.has_package_symbol(pkg_uri, sym_name)
    }

    fn packages_for_short_name(&self, short_name: &str) -> SmallVec<[Arc<str>; 2]> {
        let mut pkgs = match self.host {
            Some(host) => host.packages_for_short_name(short_name),
            None => SmallVec::new(),
        };
        for pkg in self.builtins.packages_for_short_name(short_name) {
            if !pkgs.iter().any(|existing| existing.as_ref() == pkg.as_ref()) {
                pkgs.push(pkg);
            }
        }
        pkgs
    }

    fn resolve_member(
        &self,
        class_id: &ResolvedClassId,
        member_name: &str,
        is_static: bool,
    ) -> Option<ResolvedPropertyLookup> {
        if let Some(host) = self.host {
            if let Some(found) = host.resolve_member(class_id, member_name, is_static) {
                return Some(found);
            }
        }
        self.builtins.resolve_member(class_id, member_name, is_static)
    }

    fn resolve_package_function(
        &self,
        pkg_uri: &str,
        fn_name: &str,
    ) -> Option<ExternalMemberSig> {
        if let Some(host) = self.host {
            if let Some(sig) = host.resolve_package_function(pkg_uri, fn_name) {
                return Some(sig);
            }
        }
        self.builtins
            .resolve_package_function(pkg_uri, fn_name)
            .cloned()
    }

    fn resolve_package_const(&self, pkg_uri: &str, const_name: &str) -> Option<VerifierType> {
        if let Some(host) = self.host {
            if let Some(ty) = host.resolve_package_const(pkg_uri, const_name) {
                return Some(ty);
            }
        }
        self.builtins.resolve_package_const(pkg_uri, const_name)
    }

    fn ctor_arity(&self, class_id: &ResolvedClassId) -> Option<(u32, u32, bool)> {
        if let Some(e) = self.preferred_host_entry(class_id) {
            return Some((e.ctor_min_args, e.ctor_max_args, e.ctor_has_rest));
        }
        if let Some(host) = self.host {
            if let Some(a) = host.ctor_arity(class_id) {
                return Some(a);
            }
        }
        self.builtins
            .get_class(class_id)
            .map(|d| (d.ctor_min_args, d.ctor_max_args, d.ctor_has_rest))
    }
}

/// Host-context-aware millisecond `Patch SWF` compiler for both AVM2 (`Loader.loadBytes`) and AVM1 (`loadMovie`).
pub struct PatchCompiler;

impl PatchCompiler {
    /// Compiles one or more source files into a statically verified, minimal standalone `Patch SWF`.
    ///
    /// When `host_workspace` is provided, directly mounts its `ApplicationDomainIndex` + Flash Player
    /// built-in `BuiltinCatalog` zero-copy for compile-time static disambiguation & checking.
    pub fn compile_patch_swf(
        req: &PatchCompileRequest,
        host_workspace: Option<&WorkspaceGraph>,
    ) -> Result<PatchCompileOutput, AuthorError> {
        if req.sources.is_empty() {
            return Err(AuthorError::InvalidSpec(
                "PatchCompileRequest.sources cannot be empty".to_owned(),
            ));
        }

        let started = Instant::now();
        let abc_name = req
            .abc_name
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("afdec_patch");

        match req.vm {
            AuthorVmKind::Avm2 => {
                let swf_version = if req.swf_version == 0 {
                    14
                } else if req.swf_version < 9 {
                    return Err(AuthorError::InvalidSpec(format!(
                        "AVM2 Patch SWF requires swf_version >= 9, got {}",
                        req.swf_version
                    )));
                } else {
                    req.swf_version
                };
                let preferred_movie = match (host_workspace, req.target_movie.as_deref()) {
                    (Some(ws), Some(alias)) => Some(ws.movie_id_by_alias(alias)?),
                    _ => None,
                };
                let host_domains = host_workspace.map(|ws| ws.app_domains.as_ref());
                let domain_env = PatchDomainEnv::new(host_domains, preferred_movie);

                let mut abc = AbcFileSnapshot::new_empty(AbcId(0), TagSlotId(3), abc_name);
                let mut raw_units = Vec::with_capacity(req.sources.len());

                // Phase 1: Parse all patch source units once, topologically order intra-patch
                // base classes & interfaces before subclasses, and compile into shared ABC
                for file in &req.sources {
                    raw_units.push(parse_compilation_unit(&file.source)?);
                }
                let parsed_units = sort_compilation_units_topologically(raw_units)?;
                for unit in &parsed_units {
                    compile_parsed_unit_with_options(
                        &mut abc,
                        unit,
                        Some(&domain_env),
                        abc_name,
                        Avm2CompileOptions::default(),
                    )?;
                }

                // Phase 2: Strict static disambiguation & type/member/arity checking across all units
                for unit in &parsed_units {
                    let pkg_uri = unit
                        .package
                        .name
                        .as_ref()
                        .map(|s| s.as_str().to_owned())
                        .unwrap_or_default();
                    check_compilation_unit(&abc, unit, &pkg_uri, Some(&domain_env), 0)?;
                }

                if abc.scripts.is_empty() {
                    synthesize_empty_script(&mut abc, abc_name)?;
                }

                let mut compiled_classes = Vec::with_capacity(abc.instances.len());
                for inst in &abc.instances {
                    let (ns_uri, name, _) = extract_qname_parts(&abc, inst.name);
                    let qname = if ns_uri.is_empty() {
                        name.as_str().to_owned()
                    } else {
                        format!("{ns_uri}.{name}")
                    };
                    compiled_classes.push(qname);
                }

                // Enforce Flash Player 32 `Loader.loadBytes` entry_class contract:
                // - If `entry_class` inherits from `flash.display.Sprite` (e.g. Sprite / MovieClip / host UI panel),
                //   bind `SymbolClass(0 -> entry_class)` with lazy `DoABC2.flags = 1`.
                // - If `entry_class` does NOT inherit from `Sprite` (e.g. a plain `Object` utility/hook class),
                //   binding `SymbolClass(0)` in real Flash Player 32 throws `Error #2023: Class must inherit from Sprite to link to the root`.
                //   Instead, omit `SymbolClass(0)`, emit eager `DoABC2.flags = 0`, and self-bootstrap `new EntryClass()`
                //   at the end of `entry_class`'s `ScriptInfo.init` (`sinit`)!
                let mut link_root_symbol_class: Option<String> = None;
                if let Some(ref ec) = req.entry_class {
                    let trimmed = ec.trim();
                    if !trimmed.is_empty() {
                        if !abc_contains_qname(&abc, trimmed) {
                            return Err(AuthorError::As3Dialect(DialectError::SymbolResolution {
                                line: 1,
                                column: 1,
                                span: SourceSpan::default(),
                                symbol: trimmed.to_owned(),
                                candidate_namespaces: compiled_classes.clone(),
                                message: format!(
                                    "entry_class `{trimmed}` was not defined in any patch source unit"
                                ),
                            }));
                        }
                        let normalized = trimmed.replace("::", ".");
                        let insp = inspect_class_binding(
                            std::slice::from_ref(&abc),
                            &normalized,
                            Some(&domain_env),
                        )
                        .ok_or_else(|| {
                            AuthorError::InvalidSpec(format!(
                                "failed to inspect entry_class `{normalized}`"
                            ))
                        })?;
                        if insp.is_interface {
                            return Err(AuthorError::InvalidSpec(format!(
                                "entry_class `{normalized}` is an interface and cannot be instantiated on load"
                            )));
                        }
                        if insp.ctor_min_args > 0 {
                            return Err(AuthorError::InvalidSpec(format!(
                                "entry_class `{normalized}` constructor requires {} argument(s); entry classes must be 0-arg constructible",
                                insp.ctor_min_args
                            )));
                        }
                        if insp.inherits_sprite || !insp.chain_complete_to_object {
                            link_root_symbol_class = Some(normalized);
                        } else {
                            inject_eager_sinit_bootstrap(
                                &mut abc,
                                &insp.class_id,
                                &domain_env,
                                abc_name,
                            )?;
                        }
                    }
                }

                // Phase 3: Mandatory avmplus static verification against host + built-in domain
                let mut verify_report = verify_abc(&abc, Some(&domain_env), abc_name);
                if !verify_report.ok {
                    return Err(AuthorError::VerificationFailed {
                        report: verify_report,
                    });
                }

                // Phase 4: Emit compact ABC & assemble minimal LoadBytes-ready SWF container
                let (abc_bytes, _) = emit_abc(&abc, &AbcEmitOptions { compact_pools: true })?;
                let do_abc_flags = if link_root_symbol_class.is_some() {
                    1 // lazy: triggered when Flash Player instantiates SymbolClass(0)
                } else {
                    0 // eager: runs ScriptInfo.init immediately on Loader.loadBytes
                };

                let mut tags = Vec::with_capacity(6);
                tags.push(TagSlot::new_parsed(
                    TagSlotId(1),
                    TypedTag::FileAttributes(FileAttributesTag {
                        action_script_3: true,
                        use_network: true,
                        ..FileAttributesTag::default()
                    }),
                ));
                tags.push(TagSlot::new_parsed(
                    TagSlotId(2),
                    TypedTag::SetBackgroundColor(Rgb::new(0, 0, 0)),
                ));
                tags.push(TagSlot::new_parsed(
                    TagSlotId(3),
                    TypedTag::DoAbc2(DoAbc2Tag {
                        flags: do_abc_flags,
                        name: SwfString::from_utf8(abc_name),
                        abc_data: PayloadSlice::from_owned(abc_bytes),
                    }),
                ));
                let mut next_slot = 4u32;
                if let Some(ref root_cls) = link_root_symbol_class {
                    tags.push(TagSlot::new_parsed(
                        TagSlotId(next_slot),
                        TypedTag::SymbolClass(SymbolClassTag {
                            symbols: vec![AssetExport {
                                id: CharacterId::STAGE,
                                name: SwfString::from_utf8(root_cls),
                            }],
                        }),
                    ));
                    next_slot += 1;
                }
                tags.push(TagSlot::new_parsed(TagSlotId(next_slot), TypedTag::ShowFrame));
                tags.push(TagSlot::new_parsed(TagSlotId(next_slot + 1), TypedTag::End));

                let mut header = SwfHeader {
                    compression: req.compression.to_swf(),
                    version: swf_version,
                    frame_size: Rect::new(Twips(0), Twips(20), Twips(0), Twips(20)),
                    raw_frame_size_span: None,
                    frame_rate_fixed8: 0,
                    frame_count: 1,
                    dirty: true,
                };
                header.set_fps(60.0);

                let container = SwfContainer {
                    header,
                    raw: RawSwfBuffer::new(Vec::new()),
                    tags,
                    cluster_constraints: Vec::new(),
                    trailing_bytes: None,
                    allocator: CharacterIdAllocator::new(),
                };
                let swf_rep = verify_container(&container, abc_name);
                verify_report.merge(swf_rep);
                if !verify_report.ok {
                    return Err(AuthorError::VerificationFailed {
                        report: verify_report,
                    });
                }

                let (swf_bytes, _) = emit_swf(
                    &container,
                    &EmitOptions {
                        target_compression: Some(req.compression.to_swf()),
                        preserve_trailing_bytes: false,
                        ..EmitOptions::default()
                    },
                )?;

                let elapsed = started.elapsed();
                let us = elapsed.as_micros() as u64;
                Ok(PatchCompileOutput {
                    swf_bytes,
                    vm: AuthorVmKind::Avm2,
                    entry_class: req.entry_class.clone(),
                    compiled_classes,
                    compiled_units: req.sources.len(),
                    verify_report,
                    compile_and_verify_us: us,
                    compile_and_verify_ms: elapsed.as_secs_f64() * 1000.0,
                })
            }
            AuthorVmKind::Avm1 => {
                if req
                    .entry_class
                    .as_deref()
                    .is_some_and(|s| !s.trim().is_empty())
                {
                    return Err(AuthorError::InvalidSpec(
                        "entry_class is only valid for AVM2 Patch SWFs".to_owned(),
                    ));
                }
                let swf_version = if req.swf_version == 0 {
                    // Inherit host movie SWF version (min 6) so SWF 6 hosts never hit Flash Player's
                    // SWF 6 <-> SWF 7+ `_global` sandbox isolation; fallback to 8 without a host.
                    host_workspace
                        .and_then(|ws| {
                            req.target_movie
                                .as_deref()
                                .and_then(|alias| ws.movie_by_alias(alias).ok())
                                .or_else(|| {
                                    ws.movie_order
                                        .first()
                                        .and_then(|id| ws.movies.get(id))
                                })
                        })
                        .map(|m| m.container.header.version.max(6))
                        .unwrap_or(8)
                } else if req.swf_version < 4 {
                    return Err(AuthorError::InvalidSpec(format!(
                        "AVM1 Patch SWF requires swf_version >= 4, got {}",
                        req.swf_version
                    )));
                } else {
                    req.swf_version
                };
                let opts = CompileOptions {
                    swf_version,
                    use_constant_pool: swf_version >= 5,
                    deobfuscate: false,
                };
                let uri = AfdecUri::as2(
                    abc_name,
                    As2Target::RootFrameAction {
                        frame: 1,
                        action_index: 0,
                    },
                );
                let mut combined_items = Vec::new();
                for file in &req.sources {
                    let prog = parse_as2_program(&file.source)?;
                    combined_items.extend(prog.items);
                }
                let combined_program = As2Program {
                    items: combined_items,
                };
                let compiled = compile_as2_program(&combined_program, opts, &uri)?;
                let mut verify_report = compiled.verify_report;
                let combined_actions = compiled.bytes;

                let mut tags = Vec::with_capacity(5);
                let mut next_slot = 1u32;
                if swf_version >= 8 {
                    tags.push(TagSlot::new_parsed(
                        TagSlotId(next_slot),
                        TypedTag::FileAttributes(FileAttributesTag {
                            action_script_3: false,
                            use_network: true,
                            ..FileAttributesTag::default()
                        }),
                    ));
                    next_slot += 1;
                }
                tags.push(TagSlot::new_parsed(
                    TagSlotId(next_slot),
                    TypedTag::SetBackgroundColor(Rgb::new(0, 0, 0)),
                ));
                next_slot += 1;
                tags.push(TagSlot::new_parsed(
                    TagSlotId(next_slot),
                    TypedTag::DoAction(PayloadSlice::from_owned(combined_actions)),
                ));
                next_slot += 1;
                tags.push(TagSlot::new_parsed(TagSlotId(next_slot), TypedTag::ShowFrame));
                tags.push(TagSlot::new_parsed(TagSlotId(next_slot + 1), TypedTag::End));

                let mut header = SwfHeader {
                    compression: req.compression.to_swf(),
                    version: swf_version,
                    frame_size: Rect::new(Twips(0), Twips(20), Twips(0), Twips(20)),
                    raw_frame_size_span: None,
                    frame_rate_fixed8: 0,
                    frame_count: 1,
                    dirty: true,
                };
                header.set_fps(30.0);

                let container = SwfContainer {
                    header,
                    raw: RawSwfBuffer::new(Vec::new()),
                    tags,
                    cluster_constraints: Vec::new(),
                    trailing_bytes: None,
                    allocator: CharacterIdAllocator::new(),
                };
                let swf_rep = verify_container(&container, abc_name);
                verify_report.merge(swf_rep);
                if !verify_report.ok {
                    return Err(AuthorError::VerificationFailed {
                        report: verify_report,
                    });
                }

                let (swf_bytes, _) = emit_swf(
                    &container,
                    &EmitOptions {
                        target_compression: Some(req.compression.to_swf()),
                        preserve_trailing_bytes: false,
                        ..EmitOptions::default()
                    },
                )?;
                let elapsed = started.elapsed();
                let us = elapsed.as_micros() as u64;
                Ok(PatchCompileOutput {
                    swf_bytes,
                    vm: AuthorVmKind::Avm1,
                    entry_class: None,
                    compiled_classes: Vec::new(),
                    compiled_units: req.sources.len(),
                    verify_report,
                    compile_and_verify_us: us,
                    compile_and_verify_ms: elapsed.as_secs_f64() * 1000.0,
                })
            }
        }
    }

    /// Compiles a standalone `Patch SWF` and writes it atomically to `output_path`.
    pub fn compile_and_write(
        req: &PatchCompileRequest,
        host_workspace: Option<&WorkspaceGraph>,
        output_path: impl AsRef<Path>,
    ) -> Result<PatchCompileOutput, AuthorError> {
        let out = Self::compile_patch_swf(req, host_workspace)?;
        let path = output_path.as_ref();
        crate::output::write_atomic(path, &out.swf_bytes).map_err(|e| AuthorError::Io {
            path: path.display().to_string(),
            detail: e.to_string(),
        })?;
        Ok(out)
    }
}

/// Appends `[FindPropStrict(cls_mn), ConstructProp(cls_mn, 0), Pop]` right before `ReturnVoid`
/// in `entry_id`'s `ScriptInfo.init` (`sinit`) and places that `ScriptInfo` last in `abc.scripts`
/// so all sibling patch classes/functions are initialized before `new EntryClass()` runs eagerly
/// upon `Loader.loadBytes` (`DoABC2.flags = 0`, zero `SymbolClass(0)` `#2023` violation).
fn inject_eager_sinit_bootstrap(
    abc: &mut AbcFileSnapshot,
    entry_id: &ResolvedClassId,
    domain_env: &dyn ClassHierarchyProvider,
    abc_name: &str,
) -> Result<(), AuthorError> {
    let target_cidx = abc
        .instances
        .iter()
        .position(|inst| {
            let (ns_uri, cname, _) = extract_qname_parts(abc, inst.name);
            ns_uri.as_str() == entry_id.ns_uri.as_ref() && cname.as_str() == entry_id.name.as_ref()
        })
        .ok_or_else(|| {
            AuthorError::InvalidSpec(format!(
                "entry_class `{entry_id}` not found in compiled ABC instances"
            ))
        })?;

    let (script_idx, sinit_midx, cls_mn) = abc
        .scripts
        .iter()
        .enumerate()
        .find_map(|(si, sc)| {
            sc.traits.iter().find_map(|tr| match tr.data {
                TraitData::Class { class_idx, .. } if class_idx as usize == target_cidx => {
                    Some((si, sc.init, tr.name))
                }
                _ => None,
            })
        })
        .ok_or_else(|| {
            AuthorError::InvalidSpec(format!(
                "entry_class `{entry_id}` has no registering ScriptInfo in ABC"
            ))
        })?;

    // Place entry_class's ScriptInfo last so all sibling patch scripts execute `newclass` first
    if script_idx + 1 < abc.scripts.len() {
        let entry_script = abc.scripts.remove(script_idx);
        abc.scripts.push(entry_script);
        abc.structure_dirty = true;
    }

    let (body_idx, orig_body_arc) = abc.body_for_method(sinit_midx).ok_or_else(|| {
        AuthorError::InvalidSpec(format!(
            "entry_class `{entry_id}` ScriptInfo.init has no MethodBodySlot"
        ))
    })?;

    let decoded = decode_instructions(orig_body_arc.code_bytes(&abc.backing_bytes))
        .map_err(afdec_avm2::DialectError::from)?;
    let mut ops: Vec<Avm2Op> = decoded.into_iter().map(|d| d.op).collect();
    if matches!(ops.last(), Some(Avm2Op::ReturnVoid)) {
        ops.pop();
    }
    ops.push(Avm2Op::FindPropStrict(cls_mn));
    ops.push(Avm2Op::ConstructProp {
        multiname: cls_mn,
        arg_count: 0,
    });
    ops.push(Avm2Op::Pop);
    ops.push(Avm2Op::ReturnVoid);

    let new_bytes = encode_ops(&ops).map_err(afdec_avm2::DialectError::from)?;
    let mut updated_body = (**orig_body_arc).clone();
    updated_body.code = MethodCodeStorage::Compiled(Arc::from(new_bytes));
    updated_body.dirty = true;

    let rep = verify_and_autofill_body(abc, &mut updated_body, Some(domain_env), abc_name);
    if !rep.ok {
        return Err(AuthorError::VerificationFailed { report: rep });
    }
    abc.bodies[body_idx] = Arc::new(updated_body);
    abc.structure_dirty = true;
    Ok(())
}
