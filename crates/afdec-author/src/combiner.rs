//! Native AVM2 & AVM1 Multi-SWF Combiner (`combine_multi_swf`), replacing legacy JPEXS `Packer`:
//! - **AVM2 (AS3)**: Embeds child SWFs into a single `DefineBinaryData` (`FamBin` + `FamData`),
//!   symbolically relocates `Loader` / `URLLoader` construction & subclassing via `RelocCode`,
//!   and compiles + `avmplus`-verifies `FamLoader<N>` + `FamURLLoader<N>` per domain.
//! - **AVM1 (AS1/AS2)**: Topologically resolves `ImportAssets` / `ImportAssets2`, performs
//!   single-pass `CharacterId` remapping across all Tier-1, Shape/Morph bitmap-fill, and Tier-2
//!   opaque tags, wraps child timelines into `DefineSprite`s, rewrites `GetURL2` / `GetURL(_levelN)`
//!   and `_levelN` references with obfuscation-safe reachable-action walking (preserving Tag 253
//!   cross-tag jumps and opaque-predicate junk bytes), and compiles `pack.as` natively.

use crate::builder::{sort_compilation_units_topologically, synthesize_empty_script};
use crate::error::AuthorError;
use crate::host_bundle::{
    alloc_tag_slot_id, compile_as2_actions, compile_single_as3_abc, head_end_index,
    is_container_as3, make_lazy_do_abc2, max_character_id, FAM_META_TAG_CODE,
};
use crate::patch_compiler::PatchDomainEnv;
use afdec_avm2::codec::{emit_abc, extract_abcs_from_swf, write_abc_to_swf, AbcEmitOptions};
use afdec_avm2::compile::typecheck::check_compilation_unit;
use afdec_avm2::lift::extract_qname_parts;
use afdec_avm2::op::RelocTarget;
use afdec_avm2::{
    compile_parsed_unit_with_options, decode_instructions, parse_compilation_unit, verify_abc,
    AbcFileSnapshot, Avm2CompileOptions, Avm2Op, MethodCodeStorage, MultinameInfo, NamespaceKind,
    RelocCode, RelocInstr,
};
use afdec_core::{AbcId, ByteSpan, CharacterId, TagSlotId};
use afdec_swf::tag::encode::{encode_typed_tag_body, write_record_header};
use afdec_swf::tag::{
    AssetExport, ButtonCondAction, ClipActionRecord, DefineBinaryDataTag, DefineButton2Tag,
    DefineButtonTag, DefineSpriteTag, DoInitActionTag, ExportAssetsTag, ImportAssetsTag,
    SymbolClassTag,
};
use afdec_swf::{
    emit_swf, parse_swf, tag_code, Compression, EmitOptions, HeaderEncoding, PayloadSlice,
    SwfContainer, SwfString, TagPayload, TagSlot, TypedTag,
};
use afdec_vg::{
    collect_morph_bitmap_refs, collect_shape_bitmap_refs, decode_morph_shape_data,
    decode_shape_with_style, encode_morph_shape_data, encode_shape_with_style, MorphFillStyle,
    ShapeRecord, SwfFillStyle,
};
use rustc_hash::{FxHashMap, FxHashSet};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs;
use std::path::Path;
use std::sync::Arc;

/// One child SWF file to embed into the combined movie.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct CombineSwfItem {
    /// Full filesystem path to the child `.swf`.
    pub path: String,
    /// Relative path under the game folder (forward slashes).
    pub rel: String,
    /// Optional extra URL aliases (including `*` wildcards) by which the game requests this file.
    #[serde(default)]
    pub aliases: Vec<String>,
}

/// Input specification for [`combine_multi_swf`].
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct HostCombineSwfRequest {
    pub entry_path: String,
    pub items: Vec<CombineSwfItem>,
    pub out_path: String,
    #[serde(default)]
    pub fam_loader_template: Option<String>,
    #[serde(default)]
    pub fam_url_loader_template: Option<String>,
    #[serde(default)]
    pub pack_as2_template: Option<String>,
}

/// Output summary of [`combine_multi_swf`].
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct HostCombineSwfOutput {
    pub out_path: String,
    pub bytes_written: usize,
    pub is_as3: bool,
    pub embedded: usize,
    pub hooks: usize,
    pub imports_linked: usize,
    pub skipped: Vec<String>,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone)]
struct PreparedItem {
    item: CombineSwfItem,
    bare_name: String,
    unique_bare: bool,
}

/// Combines `req.entry_path` and `req.items` into a single self-contained `.combined.swf` written
/// atomically to `req.out_path`.
pub fn combine_multi_swf(req: &HostCombineSwfRequest) -> Result<HostCombineSwfOutput, AuthorError> {
    let entry_raw = fs::read(&req.entry_path).map_err(|e| AuthorError::Io {
        path: req.entry_path.clone(),
        detail: e.to_string(),
    })?;
    let mut entry_container = parse_swf(&entry_raw)?;
    let _ = crate::host_bundle::strip_fam_bundle_tags(&mut entry_container);
    let entry_is_as3 = is_container_as3(&entry_container);

    let mut bare_counts: FxHashMap<String, usize> = FxHashMap::default();
    let mut prepared: Vec<PreparedItem> = Vec::with_capacity(req.items.len());
    for it in &req.items {
        let bare = Path::new(&it.path)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(&it.rel);
        let norm_bare = norm_url(bare);
        *bare_counts.entry(norm_bare.clone()).or_insert(0) += 1;
        prepared.push(PreparedItem {
            item: it.clone(),
            bare_name: norm_bare,
            unique_bare: true,
        });
    }
    for p in &mut prepared {
        p.unique_bare = bare_counts.get(&p.bare_name).copied().unwrap_or(0) == 1;
    }

    let mut out = if entry_is_as3 {
        pack_avm2(req, entry_container, &prepared)?
    } else {
        pack_avm1(req, entry_container, &prepared)?
    };

    // Mandatory container round-trip sanity check before reporting success
    let written = fs::read(&req.out_path).map_err(|e| AuthorError::Io {
        path: req.out_path.clone(),
        detail: e.to_string(),
    })?;
    let _ = parse_swf(&written)?;
    out.bytes_written = written.len();
    Ok(out)
}

fn norm_url(u: &str) -> String {
    let mut s = u;
    if let Some(q) = s.find('?') {
        s = &s[..q];
    }
    if let Some(h) = s.find('#') {
        s = &s[..h];
    }
    let mut norm = s.replace('\\', "/").to_ascii_lowercase();
    while norm.contains("//") {
        norm = norm.replace("//", "/");
    }
    let mut slice = norm.as_str();
    loop {
        if let Some(rest) = slice.strip_prefix("./") {
            slice = rest;
        } else if let Some(rest) = slice.strip_prefix('/') {
            slice = rest;
        } else {
            break;
        }
    }
    slice.to_owned()
}

fn quote_as_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        if ch == '"' || ch == '\\' {
            out.push('\\');
            out.push(ch);
        } else if (ch as u32) < 32 {
            out.push(' ');
        } else {
            out.push(ch);
        }
    }
    out.push('"');
    out
}

fn percent_decode_utf8(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0usize;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            let h1 = (b[i + 1] as char).to_digit(16);
            let h2 = (b[i + 2] as char).to_digit(16);
            if let (Some(a), Some(c)) = (h1, h2) {
                out.push(((a << 4) | c) as u8);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8(out).unwrap_or_else(|_| s.to_owned())
}

fn fold_and_decode_url_key(u: &str) -> String {
    let base = norm_url(u);
    let decoded = if base.contains('%') {
        percent_decode_utf8(&base).to_ascii_lowercase()
    } else {
        base
    };
    let mut stack: Vec<&str> = Vec::new();
    for seg in decoded.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            stack.pop();
        } else {
            stack.push(seg);
        }
    }
    stack.join("/")
}

fn collect_item_keys(p: &PreparedItem) -> (Vec<String>, Vec<String>) {
    let mut plain = Vec::new();
    let mut wild = Vec::new();
    let mut push_plain = |k: String| {
        if !k.is_empty() && !plain.contains(&k) {
            plain.push(k);
        }
    };
    let rel_norm = norm_url(&p.item.rel);
    let rel_folded = fold_and_decode_url_key(&p.item.rel);
    push_plain(rel_norm);
    push_plain(rel_folded);
    if p.unique_bare {
        push_plain(p.bare_name.clone());
        push_plain(fold_and_decode_url_key(&p.bare_name));
    }
    for a in &p.item.aliases {
        let trimmed = a.trim();
        if trimmed.is_empty() {
            continue;
        }
        let n = norm_url(trimmed);
        if n.contains('*') {
            if !wild.contains(&n) {
                wild.push(n);
            }
        } else {
            let f = fold_and_decode_url_key(trimmed);
            push_plain(n);
            push_plain(f);
        }
    }
    (plain, wild)
}

// ============================================================================
// AVM2 Multi-SWF Combiner
// ============================================================================

fn pack_avm2(
    req: &HostCombineSwfRequest,
    mut entry: SwfContainer,
    items: &[PreparedItem],
) -> Result<HostCombineSwfOutput, AuthorError> {
    let loader_tpl = req
        .fam_loader_template
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| {
            AuthorError::InvalidSpec(
                "fam_loader_template is required for AVM2 multi-SWF combining".to_owned(),
            )
        })?;
    let urlloader_tpl = req
        .fam_url_loader_template
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| {
            AuthorError::InvalidSpec(
                "fam_url_loader_template is required for AVM2 multi-SWF combining".to_owned(),
            )
        })?;

    let mut blob: Vec<u8> = Vec::new();
    let mut table = String::new();
    let mut wilds = String::new();
    let mut skipped = Vec::new();
    let mut warnings = Vec::new();
    let mut hooks = 0usize;
    let mut embedded = 0usize;
    let mut domain_num = 0usize;

    for p in items {
        let raw = match fs::read(&p.item.path) {
            Ok(b) => b,
            Err(e) => {
                skipped.push(format!("{}: {e}", p.item.rel));
                continue;
            }
        };
        let looks_like_swf = raw.len() >= 3 && matches!(&raw[..3], b"FWS" | b"CWS" | b"ZWS");
        let child_bytes = if looks_like_swf {
            let mut child = match parse_swf(&raw) {
                Ok(c) => c,
                Err(e) => {
                    skipped.push(format!("{}: {e}", p.item.rel));
                    continue;
                }
            };
            let (child_stripped, _) = crate::host_bundle::strip_fam_bundle_tags(&mut child);
            domain_num += 1;
            if is_container_as3(&child) {
                hooks += hook_avm2_container(&mut child, domain_num, loader_tpl, urlloader_tpl)?;
                let (emitted, _) = emit_swf(
                    &child,
                    &EmitOptions {
                        target_compression: Some(Compression::Zlib),
                        preserve_trailing_bytes: true,
                        ..EmitOptions::default()
                    },
                )?;
                emitted
            } else {
                if container_mentions_swf(&child) {
                    warnings.push(format!(
                        "{} is an ActionScript 1/2 movie inside an ActionScript 3 game; files it loads itself are still read from disk.",
                        p.item.rel
                    ));
                }
                if child_stripped {
                    let (emitted, _) = emit_swf(
                        &child,
                        &EmitOptions {
                            target_compression: Some(Compression::Zlib),
                            preserve_trailing_bytes: true,
                            ..EmitOptions::default()
                        },
                    )?;
                    emitted
                } else {
                    raw
                }
            }
        } else {
            raw
        };

        let off = blob.len();
        let len = child_bytes.len();
        blob.extend_from_slice(&child_bytes);

        let (plain, wild) = collect_item_keys(p);
        for k in plain {
            table.push_str(&format!(
                "            T[{}] = [{off}, {len}];\n",
                quote_as_str(&format!("f:{k}"))
            ));
        }
        for w in wild {
            wilds.push_str(&format!(
                "            W.push([{}, {off}, {len}]);\n",
                quote_as_str(&w)
            ));
        }
        embedded += 1;
    }

    hooks += hook_avm2_container(&mut entry, 0, loader_tpl, urlloader_tpl)?;
    let bin_id_num = max_character_id(&entry).checked_add(1).ok_or_else(|| {
        AuthorError::InvalidSpec("the entry file has no free CharacterId left".to_owned())
    })?;
    if bin_id_num == 0 {
        return Err(AuthorError::InvalidSpec(
            "the entry file has no free CharacterId left".to_owned(),
        ));
    }
    let bin_id = CharacterId(bin_id_num);

    let fam_bin_src = "package {\n import flash.utils.ByteArray;\n public class FamBin extends ByteArray {\n  public function FamBin() {\n   super();\n  }\n }\n}\n";
    let fam_data_src = format!(
        "package {{\n import flash.utils.ByteArray;\n import flash.utils.getDefinitionByName;\n public class FamData {{\n\
  private static var blob:ByteArray;\n  private static var T:Object;\n  private static var W:Array;\n\
  private static function init():void {{\n            T = {{}};\n            W = [];\n{table}{wilds}  }}\n\
  private static function wild(p:String, s:String):Boolean {{\n\
   var parts:Array = p.split(\"*\");\n   if (parts.length == 1) return p == s;\n\
   if (s.substr(0, parts[0].length) != parts[0]) return false;\n   var pos:int = parts[0].length;\n\
   for (var k:int = 1; k < parts.length - 1; k++) {{\n    var j:int = s.indexOf(parts[k], pos);\n    if (j < 0) return false;\n    pos = j + parts[k].length;\n   }}\n\
   var last:String = parts[parts.length - 1];\n   return s.length - last.length >= pos && s.substr(s.length - last.length) == last;\n  }}\n\
  public static function find(url:String):ByteArray {{\n   if (url == null) return null;\n   if (T == null) init();\n\
   var u:String = url;\n   var i:int = u.indexOf(\"?\");\n   if (i >= 0) u = u.substr(0, i);\n   i = u.indexOf(\"#\");\n   if (i >= 0) u = u.substr(0, i);\n\
   if (u.indexOf(\"%\") >= 0) {{\n    try {{ u = decodeURIComponent(u); }} catch (_de:Error) {{}}\n   }}\n\
   u = u.split(\"\\\\\").join(\"/\").toLowerCase();\n\
   var segs:Array = u.split(\"/\");\n   var acc:Array = [];\n   for (var si:int = 0; si < segs.length; si++) {{\n    var seg:String = segs[si];\n    if (seg == \"\" || seg == \".\") continue;\n    if (seg == \"..\") {{ if (acc.length > 0) acc.pop(); }} else {{ acc.push(seg); }}\n   }}\n   u = acc.join(\"/\");\n\
   var e:Array = T[\"f:\" + u] as Array;\n\
   var t:String = u;\n   while (e == null) {{\n    i = t.indexOf(\"/\");\n    if (i < 0) break;\n    t = t.substr(i + 1);\n    e = T[\"f:\" + t] as Array;\n   }}\n\
   if (e == null) {{\n    for (var k:int = 0; k < W.length; k++) {{\n     if (wild(W[k][0], u)) {{\n      e = [W[k][1], W[k][2]];\n      break;\n     }}\n    }}\n   }}\n\
   if (e == null) return null;\n   if (blob == null) blob = new (getDefinitionByName(\"FamBin\") as Class)() as ByteArray;\n\
   var o:ByteArray = new ByteArray();\n   o.writeBytes(blob, e[0], e[1]);\n   o.position = 0;\n   return o;\n  }}\n }}\n}}\n"
    );

    let builtin_env = PatchDomainEnv::new(None, None);
    let bin_abc = compile_single_as3_abc("fambin", fam_bin_src, &builtin_env)?;
    let (bin_abc_bytes, _) = emit_abc(&bin_abc, &AbcEmitOptions { compact_pools: true })?;
    let data_abc = compile_single_as3_abc("famdata", &fam_data_src, &builtin_env)?;
    let (data_abc_bytes, _) = emit_abc(&data_abc, &AbcEmitOptions { compact_pools: true })?;

    let mut next_slot = alloc_tag_slot_id(&entry).0;
    let mut alloc_slot = || {
        let s = TagSlotId(next_slot);
        next_slot = next_slot.saturating_add(1);
        s
    };

    let gen = vec![
        TagSlot::new_parsed(
            alloc_slot(),
            TypedTag::DefineBinaryData(DefineBinaryDataTag {
                id: bin_id,
                reserved: 0,
                data: PayloadSlice::from_owned(blob),
            }),
        ),
        make_lazy_do_abc2(alloc_slot(), "fambin", bin_abc_bytes),
        make_lazy_do_abc2(alloc_slot(), "famdata", data_abc_bytes),
        TagSlot::new_parsed(
            alloc_slot(),
            TypedTag::SymbolClass(SymbolClassTag {
                symbols: vec![AssetExport {
                    id: bin_id,
                    name: SwfString::from_utf8("FamBin"),
                }],
            }),
        ),
    ];
    let insert_at = head_end_index(&entry);
    entry.tags.splice(insert_at..insert_at, gen);

    if hooks == 0 {
        warnings.push(
            "No place where the game creates a Loader or URLLoader was found, so the embedded files may never be asked for (the game may load through URLStream or sockets)."
                .to_owned(),
        );
    }

    let (out_bytes, _) = emit_swf(
        &entry,
        &EmitOptions {
            target_compression: Some(Compression::Zlib),
            preserve_trailing_bytes: true,
            ..EmitOptions::default()
        },
    )?;
    crate::output::write_atomic(Path::new(&req.out_path), &out_bytes).map_err(|e| {
        AuthorError::Io {
            path: req.out_path.clone(),
            detail: e.to_string(),
        }
    })?;

    Ok(HostCombineSwfOutput {
        out_path: req.out_path.clone(),
        bytes_written: out_bytes.len(),
        is_as3: true,
        embedded,
        hooks,
        imports_linked: 0,
        skipped,
        warnings,
    })
}

fn hook_avm2_container(
    container: &mut SwfContainer,
    domain_num: usize,
    loader_tpl: &str,
    urlloader_tpl: &str,
) -> Result<usize, AuthorError> {
    let mut abcs = extract_abcs_from_swf(container)?;
    let mut changed = 0usize;
    for abc in &mut abcs {
        let c = redirect_abc_loaders(abc, domain_num)?;
        if c > 0 {
            changed += c;
            write_abc_to_swf(
                container,
                abc,
                &AbcEmitOptions {
                    compact_pools: false,
                },
            )?;
        }
    }

    // Compile FamLoader<N> and FamURLLoader<N> together into a single verified ABC block
    // (`FamURLLoader<N>` statically calls `FamLoader<N>.find`).
    let n_str = domain_num.to_string();
    let loader_src = loader_tpl.replace("__N__", &n_str);
    let urlloader_src = urlloader_tpl.replace("__N__", &n_str);
    let abc_name = format!("famld{domain_num}");
    let builtin_env = PatchDomainEnv::new(None, None);

    let mut loader_abc = AbcFileSnapshot::new_empty(AbcId(0), TagSlotId(1), &abc_name);
    let units = sort_compilation_units_topologically(vec![
        parse_compilation_unit(&loader_src)?,
        parse_compilation_unit(&urlloader_src)?,
    ])?;
    for u in &units {
        compile_parsed_unit_with_options(
            &mut loader_abc,
            u,
            Some(&builtin_env),
            &abc_name,
            Avm2CompileOptions::default(),
        )?;
    }
    for u in &units {
        let pkg = u
            .package
            .name
            .as_ref()
            .map(|s| s.as_str().to_owned())
            .unwrap_or_default();
        check_compilation_unit(&loader_abc, u, &pkg, Some(&builtin_env), 0)?;
    }
    if loader_abc.scripts.is_empty() {
        synthesize_empty_script(&mut loader_abc, &abc_name)?;
    }
    let rep = verify_abc(&loader_abc, Some(&builtin_env), &abc_name);
    if !rep.ok {
        return Err(AuthorError::VerificationFailed { report: rep });
    }
    let (loader_abc_bytes, _) = emit_abc(&loader_abc, &AbcEmitOptions { compact_pools: true })?;

    let slot_id = alloc_tag_slot_id(container);
    let pos = head_end_index(container);
    container
        .tags
        .insert(pos, make_lazy_do_abc2(slot_id, &abc_name, loader_abc_bytes));
    Ok(changed)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RedirectStackVal {
    FindProp { idx: usize, mn: u32 },
    GetLex { idx: usize, mn: u32 },
    GetProp { find_idx: usize, prop_idx: usize, mn: u32 },
    Other,
}

fn mn_rt_args(abc: &AbcFileSnapshot, mn: u32) -> usize {
    abc.cpool
        .get_multiname(mn)
        .ok()
        .flatten()
        .map_or(0, |m| m.runtime_stack_args() as usize)
}

fn pop_n(stack: &mut Vec<RedirectStackVal>, n: usize) {
    let new_len = stack.len().saturating_sub(n);
    stack.truncate(new_len);
}

fn pop_one(stack: &mut Vec<RedirectStackVal>) -> RedirectStackVal {
    stack.pop().unwrap_or(RedirectStackVal::Other)
}

fn avm2_op_pop_push(op: &Avm2Op, abc: &AbcFileSnapshot) -> (usize, usize) {
    match op {
        Avm2Op::Bkpt
        | Avm2Op::Nop
        | Avm2Op::Dxns(_)
        | Avm2Op::Kill(_)
        | Avm2Op::Label
        | Avm2Op::PopScope
        | Avm2Op::ReturnVoid
        | Avm2Op::IncLocal(_)
        | Avm2Op::DecLocal(_)
        | Avm2Op::IncLocalI(_)
        | Avm2Op::DecLocalI(_)
        | Avm2Op::Debug { .. }
        | Avm2Op::DebugLine(_)
        | Avm2Op::DebugFile(_)
        | Avm2Op::BkptLine(_)
        | Avm2Op::Timestamp
        | Avm2Op::Jump(_) => (0, 0),

        Avm2Op::Throw
        | Avm2Op::DxnsLate
        | Avm2Op::IfTrue(_)
        | Avm2Op::IfFalse(_)
        | Avm2Op::LookupSwitch { .. }
        | Avm2Op::PushWith
        | Avm2Op::Pop
        | Avm2Op::PushScope
        | Avm2Op::ReturnValue
        | Avm2Op::SetLocal(_)
        | Avm2Op::SetLocal0
        | Avm2Op::SetLocal1
        | Avm2Op::SetLocal2
        | Avm2Op::SetLocal3
        | Avm2Op::SetGlobalSlot(_) => (1, 0),

        Avm2Op::IfNlt(_)
        | Avm2Op::IfNle(_)
        | Avm2Op::IfNgt(_)
        | Avm2Op::IfNge(_)
        | Avm2Op::IfEq(_)
        | Avm2Op::IfNe(_)
        | Avm2Op::IfLt(_)
        | Avm2Op::IfLe(_)
        | Avm2Op::IfGt(_)
        | Avm2Op::IfGe(_)
        | Avm2Op::IfStrictEq(_)
        | Avm2Op::IfStrictNe(_)
        | Avm2Op::Si8
        | Avm2Op::Si16
        | Avm2Op::Si32
        | Avm2Op::Sf32
        | Avm2Op::Sf64
        | Avm2Op::Sf32x4
        | Avm2Op::SetSlot(_) => (2, 0),

        Avm2Op::SetSuper(mn) | Avm2Op::SetProperty(mn) | Avm2Op::InitProperty(mn) => {
            (2 + mn_rt_args(abc, *mn), 0)
        }

        Avm2Op::PushNull
        | Avm2Op::PushUndefined
        | Avm2Op::PushFloat(_)
        | Avm2Op::PushByte(_)
        | Avm2Op::PushShort(_)
        | Avm2Op::PushTrue
        | Avm2Op::PushFalse
        | Avm2Op::PushNan
        | Avm2Op::PushString(_)
        | Avm2Op::PushInt(_)
        | Avm2Op::PushUint(_)
        | Avm2Op::PushDouble(_)
        | Avm2Op::PushNamespace(_)
        | Avm2Op::HasNext2 { .. }
        | Avm2Op::NewFunction(_)
        | Avm2Op::NewActivation
        | Avm2Op::NewCatch(_)
        | Avm2Op::GetLex(_)
        | Avm2Op::GetLocal(_)
        | Avm2Op::GetLocal0
        | Avm2Op::GetLocal1
        | Avm2Op::GetLocal2
        | Avm2Op::GetLocal3
        | Avm2Op::GetGlobalScope
        | Avm2Op::GetScopeObject(_)
        | Avm2Op::GetOuterScope(_)
        | Avm2Op::GetGlobalSlot(_) => (0, 1),

        Avm2Op::FindPropGlobalStrict(mn)
        | Avm2Op::FindPropGlobal(mn)
        | Avm2Op::FindPropStrict(mn)
        | Avm2Op::FindProperty(mn)
        | Avm2Op::FindDef(mn) => (mn_rt_args(abc, *mn), 1),

        Avm2Op::GetSuper(mn)
        | Avm2Op::GetDescendants(mn)
        | Avm2Op::GetProperty(mn)
        | Avm2Op::DeleteProperty(mn) => (1 + mn_rt_args(abc, *mn), 1),

        Avm2Op::GetSlot(_)
        | Avm2Op::Li8
        | Avm2Op::Li16
        | Avm2Op::Li32
        | Avm2Op::Lf32
        | Avm2Op::Lf64
        | Avm2Op::Lf32x4
        | Avm2Op::Sxi1
        | Avm2Op::Sxi8
        | Avm2Op::Sxi16
        | Avm2Op::NewClass(_)
        | Avm2Op::ConvertS
        | Avm2Op::EscXElem
        | Avm2Op::EscXAttr
        | Avm2Op::ConvertI
        | Avm2Op::ConvertU
        | Avm2Op::ConvertD
        | Avm2Op::ConvertB
        | Avm2Op::ConvertO
        | Avm2Op::CheckFilter
        | Avm2Op::ConvertF
        | Avm2Op::Unplus
        | Avm2Op::ConvertF4
        | Avm2Op::Coerce(_)
        | Avm2Op::CoerceB
        | Avm2Op::CoerceA
        | Avm2Op::CoerceI
        | Avm2Op::CoerceD
        | Avm2Op::CoerceS
        | Avm2Op::AsType(_)
        | Avm2Op::CoerceU
        | Avm2Op::CoerceO
        | Avm2Op::Negate
        | Avm2Op::Increment
        | Avm2Op::Decrement
        | Avm2Op::TypeOf
        | Avm2Op::Not
        | Avm2Op::BitNot
        | Avm2Op::IsType(_)
        | Avm2Op::IncrementI
        | Avm2Op::DecrementI
        | Avm2Op::NegateI => (1, 1),

        Avm2Op::NextName
        | Avm2Op::HasNext
        | Avm2Op::NextValue
        | Avm2Op::AsTypeLate
        | Avm2Op::Add
        | Avm2Op::Subtract
        | Avm2Op::Multiply
        | Avm2Op::Divide
        | Avm2Op::Modulo
        | Avm2Op::LShift
        | Avm2Op::RShift
        | Avm2Op::URShift
        | Avm2Op::BitAnd
        | Avm2Op::BitOr
        | Avm2Op::BitXor
        | Avm2Op::Equals
        | Avm2Op::StrictEquals
        | Avm2Op::LessThan
        | Avm2Op::LessEquals
        | Avm2Op::GreaterThan
        | Avm2Op::GreaterEquals
        | Avm2Op::InstanceOf
        | Avm2Op::IsTypeLate
        | Avm2Op::In
        | Avm2Op::AddI
        | Avm2Op::SubtractI
        | Avm2Op::MultiplyI => (2, 1),

        Avm2Op::Dup => (1, 2),
        Avm2Op::Swap => (2, 2),

        Avm2Op::Call(argc) => (2 + *argc as usize, 1),
        Avm2Op::Construct(argc)
        | Avm2Op::CallMethod { arg_count: argc, .. }
        | Avm2Op::CallStatic { arg_count: argc, .. }
        | Avm2Op::CallInterface { arg_count: argc, .. } => (1 + *argc as usize, 1),
        Avm2Op::ConstructSuper(argc) => (1 + *argc as usize, 0),
        Avm2Op::CallSuper {
            multiname,
            arg_count,
        }
        | Avm2Op::CallProperty {
            multiname,
            arg_count,
        }
        | Avm2Op::ConstructProp {
            multiname,
            arg_count,
        }
        | Avm2Op::CallPropLex {
            multiname,
            arg_count,
        } => (1 + mn_rt_args(abc, *multiname) + *arg_count as usize, 1),
        Avm2Op::CallSuperVoid {
            multiname,
            arg_count,
        }
        | Avm2Op::CallPropVoid {
            multiname,
            arg_count,
        } => (1 + mn_rt_args(abc, *multiname) + *arg_count as usize, 0),
        Avm2Op::CallSuperId => (1, 1),
        Avm2Op::ApplyType(argc) => (1 + *argc as usize, 1),
        Avm2Op::NewObject(pairs) => (2 * *pairs as usize, 1),
        Avm2Op::NewArray(n) => (*n as usize, 1),
    }
}

fn redirect_abc_loaders(abc: &mut AbcFileSnapshot, domain_num: usize) -> Result<usize, AuthorError> {
    let mut local_class_names: FxHashSet<String> = FxHashSet::default();
    for inst in &abc.instances {
        let (_, lname, _) = extract_qname_parts(abc, inst.name);
        local_class_names.insert(lname.as_str().to_owned());
    }

    let loader_qnames = find_target_class_multinames(abc, "flash.display", "Loader", false);
    let urlloader_qnames = find_target_class_multinames(abc, "flash.net", "URLLoader", false);
    let loader_mns = find_target_class_multinames(
        abc,
        "flash.display",
        "Loader",
        !local_class_names.contains("Loader"),
    );
    let urlloader_mns = find_target_class_multinames(
        abc,
        "flash.net",
        "URLLoader",
        !local_class_names.contains("URLLoader"),
    );
    if loader_mns.is_empty() && urlloader_mns.is_empty() {
        return Ok(0);
    }

    let mut remap: FxHashMap<u32, u32> = FxHashMap::default();
    let mut super_remap: FxHashMap<u32, u32> = FxHashMap::default();
    if !loader_mns.is_empty() {
        let ours = Arc::make_mut(&mut abc.cpool).intern_qname(
            NamespaceKind::PackageNamespace,
            "",
            &format!("FamLoader{domain_num}"),
        )?;
        for mn in loader_mns {
            remap.insert(mn, ours);
        }
        for mn in loader_qnames {
            super_remap.insert(mn, ours);
        }
    }
    if !urlloader_mns.is_empty() {
        let ours = Arc::make_mut(&mut abc.cpool).intern_qname(
            NamespaceKind::PackageNamespace,
            "",
            &format!("FamURLLoader{domain_num}"),
        )?;
        for mn in urlloader_mns {
            remap.insert(mn, ours);
        }
        for mn in urlloader_qnames {
            super_remap.insert(mn, ours);
        }
    }

    // 1. Rewrite subclass inheritance (`extends flash.display::Loader` / `flash.net::URLLoader`)
    //    matching strictly exact QNames on `InstanceInfo.super_name`.
    let mut changed = 0usize;
    let mut remapped_classes: FxHashMap<u32, u32> = FxHashMap::default();
    for (cidx, inst) in abc.instances.iter_mut().enumerate() {
        if let Some(&new_sup) = super_remap.get(&inst.super_name) {
            Arc::make_mut(inst).super_name = new_sup;
            abc.structure_dirty = true;
            remapped_classes.insert(cidx as u32, new_sup);
            changed += 1;
        }
    }

    // 2. Surgically rewrite ONLY constructor sites (`ConstructProp` + its matching `FindPropStrict`,
    //    `Construct` + its matching `GetLex`/`GetProperty`) and `NewClass(remapped_cidx)` base-class
    //    setup in script initializers. NEVER rewrite `is`/`as` (`GetLex` + `IsTypeLate`/`AsTypeLate`),
    //    casts (`CallProperty`), or ordinary property/method calls!
    for body_idx in 0..abc.bodies.len() {
        let orig_arc = Arc::clone(&abc.bodies[body_idx]);
        let raw_code = orig_arc.code_bytes(&abc.backing_bytes);
        let Ok(decoded) = decode_instructions(raw_code) else {
            continue;
        };
        let has_candidate = decoded.iter().any(|ins| match ins.op {
            Avm2Op::ConstructProp { multiname: mn, .. } => remap.contains_key(&mn),
            Avm2Op::Construct(_) => true,
            Avm2Op::NewClass(cidx) => remapped_classes.contains_key(&cidx),
            _ => false,
        });
        let mentions_target = decoded.iter().any(|ins| match ins.op {
            Avm2Op::FindPropStrict(mn)
            | Avm2Op::FindProperty(mn)
            | Avm2Op::GetLex(mn)
            | Avm2Op::GetProperty(mn)
            | Avm2Op::ConstructProp { multiname: mn, .. } => remap.contains_key(&mn),
            _ => false,
        });
        if !has_candidate || !mentions_target {
            continue;
        }

        let mut reloc =
            RelocCode::from_decoded(&decoded, raw_code.len() as u32, &orig_arc.exceptions);
        let n_ins = reloc.instrs.len();
        let mut entry_stacks: Vec<Option<Vec<RedirectStackVal>>> = vec![None; n_ins];
        let mut entry_scopes: Vec<Option<Option<RedirectStackVal>>> = vec![None; n_ins];
        let mut worklist: VecDeque<usize> = VecDeque::new();

        if n_ins > 0 {
            entry_stacks[0] = Some(Vec::new());
            entry_scopes[0] = Some(None);
            worklist.push_back(0);
        }
        for exc in &reloc.exceptions {
            if let RelocTarget::Label(lbl) = exc.target {
                let t = lbl.0 as usize;
                if t < n_ins && entry_stacks[t].is_none() {
                    entry_stacks[t] = Some(vec![RedirectStackVal::Other]);
                    entry_scopes[t] = Some(None);
                    worklist.push_back(t);
                }
            }
        }

        let mut rewrites: FxHashMap<usize, u32> = FxHashMap::default();
        let mut visits = 0usize;
        let max_visits = n_ins.saturating_mul(12).max(64);

        let enqueue = |tgt: usize,
                       st: &[RedirectStackVal],
                       sc: Option<RedirectStackVal>,
                       entry_stacks: &mut [Option<Vec<RedirectStackVal>>],
                       entry_scopes: &mut [Option<Option<RedirectStackVal>>],
                       worklist: &mut VecDeque<usize>| {
            if tgt >= n_ins {
                return;
            }
            match &mut entry_stacks[tgt] {
                None => {
                    entry_stacks[tgt] = Some(st.to_vec());
                    entry_scopes[tgt] = Some(sc);
                    worklist.push_back(tgt);
                }
                Some(prev) => {
                    let mut dirty = false;
                    let min_len = prev.len().min(st.len());
                    if prev.len() != min_len {
                        prev.truncate(min_len);
                        dirty = true;
                    }
                    for k in 0..min_len {
                        if prev[k] != st[k] && prev[k] != RedirectStackVal::Other {
                            prev[k] = RedirectStackVal::Other;
                            dirty = true;
                        }
                    }
                    if let Some(ref mut prev_sc) = entry_scopes[tgt] {
                        if *prev_sc != sc && prev_sc.is_some() {
                            *prev_sc = None;
                            dirty = true;
                        }
                    }
                    if dirty {
                        worklist.push_back(tgt);
                    }
                }
            }
        };

        while let Some(idx) = worklist.pop_front() {
            visits += 1;
            if visits > max_visits {
                break;
            }
            let Some(mut stack) = entry_stacks[idx].clone() else {
                continue;
            };
            let mut last_scope = entry_scopes[idx].flatten();

            match &reloc.instrs[idx] {
                RelocInstr::Branch { opcode, target } => {
                    let pops = match *opcode {
                        0x10 => 0usize,
                        0x11 | 0x12 => 1usize,
                        _ => 2usize,
                    };
                    pop_n(&mut stack, pops);
                    if let RelocTarget::Label(lbl) = *target {
                        enqueue(
                            lbl.0 as usize,
                            &stack,
                            last_scope,
                            &mut entry_stacks,
                            &mut entry_scopes,
                            &mut worklist,
                        );
                    }
                    if *opcode != 0x10 {
                        enqueue(
                            idx + 1,
                            &stack,
                            last_scope,
                            &mut entry_stacks,
                            &mut entry_scopes,
                            &mut worklist,
                        );
                    }
                }
                RelocInstr::LookupSwitch {
                    default_target,
                    case_targets,
                } => {
                    pop_n(&mut stack, 1);
                    if let RelocTarget::Label(lbl) = *default_target {
                        enqueue(
                            lbl.0 as usize,
                            &stack,
                            last_scope,
                            &mut entry_stacks,
                            &mut entry_scopes,
                            &mut worklist,
                        );
                    }
                    for ct in case_targets {
                        if let RelocTarget::Label(lbl) = *ct {
                            enqueue(
                                lbl.0 as usize,
                                &stack,
                                last_scope,
                                &mut entry_stacks,
                                &mut entry_scopes,
                                &mut worklist,
                            );
                        }
                    }
                }
                RelocInstr::Op(op) => {
                    let mut falls_through = true;
                    match op {
                        Avm2Op::FindPropStrict(mn) | Avm2Op::FindProperty(mn) => {
                            pop_n(&mut stack, mn_rt_args(abc, *mn));
                            stack.push(RedirectStackVal::FindProp { idx, mn: *mn });
                        }
                        Avm2Op::GetLex(mn) => {
                            stack.push(RedirectStackVal::GetLex { idx, mn: *mn });
                        }
                        Avm2Op::GetProperty(mn) => {
                            pop_n(&mut stack, mn_rt_args(abc, *mn));
                            let recv = pop_one(&mut stack);
                            if let RedirectStackVal::FindProp {
                                idx: find_idx,
                                mn: fmn,
                            } = recv
                            {
                                if fmn == *mn {
                                    stack.push(RedirectStackVal::GetProp {
                                        find_idx,
                                        prop_idx: idx,
                                        mn: *mn,
                                    });
                                } else {
                                    stack.push(RedirectStackVal::Other);
                                }
                            } else {
                                stack.push(RedirectStackVal::Other);
                            }
                        }
                        Avm2Op::Dup => {
                            let top = stack.last().copied().unwrap_or(RedirectStackVal::Other);
                            stack.push(top);
                        }
                        Avm2Op::Swap => {
                            let len = stack.len();
                            if len >= 2 {
                                stack.swap(len - 1, len - 2);
                            }
                        }
                        Avm2Op::PushScope => {
                            let v = pop_one(&mut stack);
                            last_scope = Some(v);
                        }
                        Avm2Op::PushWith => {
                            pop_n(&mut stack, 1);
                            last_scope = None;
                        }
                        Avm2Op::PopScope => {
                            last_scope = None;
                        }
                        Avm2Op::ConstructProp {
                            multiname,
                            arg_count,
                        } => {
                            pop_n(&mut stack, *arg_count as usize + mn_rt_args(abc, *multiname));
                            let recv = pop_one(&mut stack);
                            if let Some(&target_mn) = remap.get(multiname) {
                                rewrites.insert(idx, target_mn);
                                if let RedirectStackVal::FindProp {
                                    idx: fi,
                                    mn: fmn,
                                } = recv
                                {
                                    if remap.get(&fmn) == Some(&target_mn) {
                                        rewrites.insert(fi, target_mn);
                                    }
                                }
                            }
                            stack.push(RedirectStackVal::Other);
                        }
                        Avm2Op::Construct(arg_count) => {
                            pop_n(&mut stack, *arg_count as usize);
                            let ctor = pop_one(&mut stack);
                            match ctor {
                                RedirectStackVal::GetLex { idx: gi, mn } => {
                                    if let Some(&target_mn) = remap.get(&mn) {
                                        rewrites.insert(gi, target_mn);
                                    }
                                }
                                RedirectStackVal::GetProp {
                                    find_idx,
                                    prop_idx,
                                    mn,
                                } => {
                                    if let Some(&target_mn) = remap.get(&mn) {
                                        rewrites.insert(find_idx, target_mn);
                                        rewrites.insert(prop_idx, target_mn);
                                    }
                                }
                                _ => {}
                            }
                            stack.push(RedirectStackVal::Other);
                        }
                        Avm2Op::NewClass(cidx) => {
                            let base = pop_one(&mut stack);
                            if let Some(&expected_sup) = remapped_classes.get(cidx) {
                                let mut rewrite_origin = |val: RedirectStackVal| match val {
                                    RedirectStackVal::GetLex { idx: gi, mn } => {
                                        if remap.get(&mn) == Some(&expected_sup) {
                                            rewrites.insert(gi, expected_sup);
                                        }
                                    }
                                    RedirectStackVal::GetProp {
                                        find_idx,
                                        prop_idx,
                                        mn,
                                    } => {
                                        if remap.get(&mn) == Some(&expected_sup) {
                                            rewrites.insert(find_idx, expected_sup);
                                            rewrites.insert(prop_idx, expected_sup);
                                        }
                                    }
                                    _ => {}
                                };
                                rewrite_origin(base);
                                if let Some(sc_val) = last_scope {
                                    rewrite_origin(sc_val);
                                }
                            }
                            stack.push(RedirectStackVal::Other);
                        }
                        Avm2Op::ReturnVoid | Avm2Op::ReturnValue | Avm2Op::Throw => {
                            let (pops, _) = avm2_op_pop_push(op, abc);
                            pop_n(&mut stack, pops);
                            falls_through = false;
                        }
                        _ => {
                            let (pops, pushes) = avm2_op_pop_push(op, abc);
                            pop_n(&mut stack, pops);
                            for _ in 0..pushes {
                                stack.push(RedirectStackVal::Other);
                            }
                        }
                    }

                    if falls_through {
                        enqueue(
                            idx + 1,
                            &stack,
                            last_scope,
                            &mut entry_stacks,
                            &mut entry_scopes,
                            &mut worklist,
                        );
                    }
                }
            }
        }

        if rewrites.is_empty() {
            continue;
        }
        for (i, new_mn) in rewrites {
            if let RelocInstr::Op(ref mut op) = reloc.instrs[i] {
                match op {
                    Avm2Op::FindPropStrict(ref mut mn)
                    | Avm2Op::FindProperty(ref mut mn)
                    | Avm2Op::GetLex(ref mut mn)
                    | Avm2Op::GetProperty(ref mut mn) => {
                        *mn = new_mn;
                        changed += 1;
                    }
                    Avm2Op::ConstructProp {
                        multiname: ref mut mn,
                        ..
                    } => {
                        *mn = new_mn;
                        changed += 1;
                    }
                    _ => {}
                }
            }
        }

        let (new_code, new_excs) = reloc.encode()?;
        let mut updated = (*orig_arc).clone();
        updated.code = MethodCodeStorage::Compiled(Arc::from(new_code));
        updated.exceptions = new_excs;
        updated.dirty = true;
        abc.bodies[body_idx] = Arc::new(updated);
    }

    Ok(changed)
}

fn find_target_class_multinames(
    abc: &AbcFileSnapshot,
    pkg_uri: &str,
    class_name: &str,
    allow_ns_set_multiname: bool,
) -> Vec<u32> {
    let mut hits = Vec::new();
    for (mn_idx, mn) in abc.cpool.iter_multinames_from(1) {
        match mn {
            MultinameInfo::QName { ns, name } => {
                let name_matches = abc
                    .cpool
                    .get_string(*name)
                    .ok()
                    .flatten()
                    .is_some_and(|s| s.as_str() == class_name);
                if !name_matches {
                    continue;
                }
                let ns_matches = abc
                    .cpool
                    .get_namespace(*ns)
                    .ok()
                    .flatten()
                    .is_some_and(|ns_info| {
                        ns_info.kind == NamespaceKind::PackageNamespace
                            && abc
                                .cpool
                                .get_string(ns_info.name)
                                .ok()
                                .flatten()
                                .is_some_and(|u| u.as_str() == pkg_uri)
                    });
                if ns_matches {
                    hits.push(mn_idx);
                }
            }
            MultinameInfo::Multiname { name, ns_set } if allow_ns_set_multiname => {
                let name_matches = abc
                    .cpool
                    .get_string(*name)
                    .ok()
                    .flatten()
                    .is_some_and(|s| s.as_str() == class_name);
                if !name_matches {
                    continue;
                }
                let set_has_pkg = abc
                    .cpool
                    .get_ns_set(*ns_set)
                    .ok()
                    .flatten()
                    .is_some_and(|set| {
                        set.as_slice().iter().any(|&ns_idx| {
                            abc.cpool
                                .get_namespace(ns_idx)
                                .ok()
                                .flatten()
                                .is_some_and(|ns_info| {
                                    ns_info.kind == NamespaceKind::PackageNamespace
                                        && abc
                                            .cpool
                                            .get_string(ns_info.name)
                                            .ok()
                                            .flatten()
                                            .is_some_and(|u| u.as_str() == pkg_uri)
                                })
                        })
                    });
                if set_has_pkg {
                    hits.push(mn_idx);
                }
            }
            _ => {}
        }
    }
    hits
}

fn container_mentions_swf(container: &SwfContainer) -> bool {
    let raw = container.raw.as_slice();
    raw.windows(4).any(|w| {
        w[0] == b'.'
            && (w[1] | 0x20) == b's'
            && (w[2] | 0x20) == b'w'
            && (w[3] | 0x20) == b'f'
    })
}

// ============================================================================
// AVM1 Multi-SWF Combiner
// ============================================================================

struct Avm1ChildSource {
    prep_idx: usize,
    container: SwfContainer,
    imports: Vec<(String, Vec<(CharacterId, String)>)>,
    exports: FxHashMap<String, CharacterId>,
}

fn pack_avm1(
    req: &HostCombineSwfRequest,
    mut entry: SwfContainer,
    items: &[PreparedItem],
) -> Result<HostCombineSwfOutput, AuthorError> {
    if entry.header.version < 6 {
        return Err(AuthorError::InvalidSpec(format!(
            "the entry file is a SWF {} movie; combining needs SWF 6 or later",
            entry.header.version
        )));
    }
    let pack_tpl = req
        .pack_as2_template
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| {
            AuthorError::InvalidSpec(
                "pack_as2_template is required for AVM1 multi-SWF combining".to_owned(),
            )
        })?;

    let entry_name = Path::new(&req.entry_path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("entry.swf")
        .to_owned();
    let entry_imports = extract_imports(&entry);
    let entry_exports = extract_export_ids(&entry);

    let mut skipped = Vec::new();
    let mut warnings = Vec::new();
    let mut children: Vec<Avm1ChildSource> = Vec::new();
    let mut key_to_child: FxHashMap<String, Option<usize>> = FxHashMap::default();
    // `None` denotes the entry movie itself
    key_to_child.insert(norm_url(&entry_name), None);

    for (prep_idx, p) in items.iter().enumerate() {
        let raw = match fs::read(&p.item.path) {
            Ok(b) => b,
            Err(e) => {
                skipped.push(format!("{}: {e}", p.item.rel));
                continue;
            }
        };
        let mut c = match parse_swf(&raw) {
            Ok(parsed) => parsed,
            Err(e) => {
                skipped.push(format!("{}: {e}", p.item.rel));
                continue;
            }
        };
        let _ = crate::host_bundle::strip_fam_bundle_tags(&mut c);
        if is_container_as3(&c) {
            skipped.push(format!(
                "{}: an ActionScript 3 movie, which an ActionScript 1/2 game cannot load",
                p.item.rel
            ));
            continue;
        }
        let child_idx = children.len();
        let imps = extract_imports(&c);
        children.push(Avm1ChildSource {
            prep_idx,
            container: c,
            imports: imps,
            exports: FxHashMap::default(),
        });
        let (plain, _) = collect_item_keys(p);
        for k in plain {
            key_to_child.entry(k).or_insert(Some(child_idx));
        }
    }

    // Topological ordering so imported libraries are placed before movies importing from them
    let mut order: Vec<usize> = Vec::with_capacity(children.len());
    let mut state = vec![0u8; children.len()]; // 0 = unvisited, 1 = visiting, 2 = done
    fn visit_child(
        idx: usize,
        children: &[Avm1ChildSource],
        key_to_child: &FxHashMap<String, Option<usize>>,
        state: &mut [u8],
        order: &mut Vec<usize>,
    ) {
        if state[idx] != 0 {
            return;
        }
        state[idx] = 1;
        for (url, _) in &children[idx].imports {
            if let Some(&Some(dep_idx)) = lookup_by_url_suffix(url, key_to_child) {
                if dep_idx != idx {
                    visit_child(dep_idx, children, key_to_child, state, order);
                }
            }
        }
        state[idx] = 2;
        order.push(idx);
    }
    for idx in 0..children.len() {
        visit_child(idx, &children, &key_to_child, &mut state, &mut order);
    }

    let mut next_id_u32 = u32::from(
        max_character_id(&entry).max(max_import_char_id(&entry_imports)),
    ) + 1;
    let mut has_jpeg_tables = entry
        .tags
        .iter()
        .any(|t| t.code == tag_code::JPEG_TABLES);
    let mut seen_export_owners: FxHashMap<String, String> = FxHashMap::default();
    record_export_names(&entry, &entry_name, &mut seen_export_owners, None);

    let mut gen_tags: Vec<TagSlot> = Vec::new();
    let mut next_slot_num = alloc_tag_slot_id(&entry).0 + 10_000;
    let mut alloc_slot = || {
        let id = TagSlotId(next_slot_num);
        next_slot_num = next_slot_num.saturating_add(1);
        id
    };

    let mut table = String::new();
    let mut old_rules: Vec<String> = Vec::new();
    let mut entry_ids_used_by_children: FxHashSet<CharacterId> = FxHashSet::default();
    let mut max_compat_ver = entry.header.version;
    let mut total_hooks = 0usize;
    let mut total_linked = 0usize;
    let mut embedded = 0usize;

    for (embed_seq0, &child_idx) in order.iter().enumerate() {
        let p = &items[children[child_idx].prep_idx];
        let child_ver = children[child_idx].container.header.version;
        if (child_ver >= 7) == (entry.header.version >= 7) && child_ver > max_compat_ver {
            max_compat_ver = child_ver;
        }

        // Resolve ImportAssets against entry_exports and already-placed sibling children
        let mut resolved: FxHashMap<CharacterId, CharacterId> = FxHashMap::default();
        let mut outside: BTreeSet<CharacterId> = BTreeSet::new();
        for (url, list) in &children[child_idx].imports {
            let target = lookup_by_url_suffix(url, &key_to_child).copied();
            for &(local_id, ref sym_name) in list {
                let found = match target {
                    Some(None) => {
                        let eid = entry_exports.get(sym_name).copied();
                        if let Some(id) = eid {
                            entry_ids_used_by_children.insert(id);
                        }
                        eid
                    }
                    Some(Some(dep_idx)) if dep_idx != child_idx => {
                        children[dep_idx].exports.get(sym_name).copied()
                    }
                    _ => None,
                };
                if let Some(remote_id) = found {
                    resolved.insert(local_id, remote_id);
                } else {
                    outside.insert(local_id);
                }
            }
        }
        total_linked += resolved.len();

        // Collect all local defined + outside-imported CharacterIds and build a 1-pass remap table
        let mut local_ids: BTreeSet<CharacterId> = collect_all_defined_ids(&children[child_idx].container);
        for &oid in &outside {
            local_ids.insert(oid);
        }
        for rid in resolved.keys() {
            local_ids.remove(rid);
        }

        let mut id_map: FxHashMap<CharacterId, CharacterId> = resolved.clone();
        let mut moved_outside: FxHashMap<CharacterId, CharacterId> = FxHashMap::default();
        for cid in local_ids {
            if cid.is_stage() {
                continue;
            }
            if next_id_u32 > 65_535 {
                return Err(AuthorError::InvalidSpec(
                    "the game uses more than 65535 symbols; the files cannot share one SWF"
                        .to_owned(),
                ));
            }
            let new_cid = CharacterId(next_id_u32 as u16);
            next_id_u32 += 1;
            id_map.insert(cid, new_cid);
            if outside.contains(&cid) {
                moved_outside.insert(cid, new_cid);
            }
        }

        if next_id_u32 > 65_535 {
            return Err(AuthorError::InvalidSpec(
                "the game uses more than 65535 symbols; the files cannot share one SWF".to_owned(),
            ));
        }
        let sprite_id = CharacterId(next_id_u32 as u16);
        next_id_u32 += 1;

        let mut child_container = children[child_idx].container.clone();
        remap_container_character_ids(&mut child_container, &id_map)?;

        // Rewrite button & clip actions, then cross-tag timeline frame scripts
        total_hooks += rewrite_button_and_clip_actions(&mut child_container, child_ver);
        children[child_idx].exports = extract_export_ids(&child_container);

        if child_ver != entry.header.version && ((child_ver < 7) != (entry.header.version < 7)) {
            old_rules.push(p.item.rel.clone());
        }
        if !outside.is_empty() {
            warnings.push(format!(
                "{} imports {} library symbols from a file that is not embedded; that file is still read from disk.",
                p.item.rel,
                outside.len()
            ));
        }

        let child_raw = child_container.raw.clone();
        let mut inner_slots: Vec<TagSlot> = Vec::new();
        let mut def_slots: Vec<TagSlot> = Vec::new();
        for slot in child_container.tags {
            if slot.code == tag_code::END {
                continue;
            }
            if is_sprite_timeline_tag(slot.code)
                || (is_avm1_code_tag(slot.code) && slot.code != tag_code::DO_INIT_ACTION)
            {
                inner_slots.push(slot);
            } else {
                def_slots.push(slot);
            }
        }

        let (inner_ok, inner_hooks) =
            rewrite_avm1_timeline_slots(&mut inner_slots, child_raw.as_slice(), child_ver);
        total_hooks += inner_hooks;
        if !inner_ok {
            warnings.push(format!(
                "{}: some frame scripts could not be rewritten (they grew past what their tag can hold); loads in them still read from disk.",
                p.item.rel
            ));
        }
        let (def_ok, def_hooks) =
            rewrite_avm1_timeline_slots(&mut def_slots, child_raw.as_slice(), child_ver);
        total_hooks += def_hooks;
        if !def_ok {
            warnings.push(format!(
                "{}: some scripts could not be rewritten; loads in them still read from disk.",
                p.item.rel
            ));
        }

        // Materialize borrowed spans from `child_raw` into owned payloads before moving slots into `entry`!
        for slot in &mut inner_slots {
            detach_slot_from_raw(slot, child_raw.as_slice(), child_ver)?;
        }
        for slot in &mut def_slots {
            detach_slot_from_raw(slot, child_raw.as_slice(), child_ver)?;
        }

        for slot in def_slots {
            if slot.code == tag_code::JPEG_TABLES {
                if !has_jpeg_tables {
                    gen_tags.push(slot);
                    has_jpeg_tables = true;
                } else {
                    warnings.push(format!(
                        "{} has its own JPEG tables; old-style JPEG images of that file may show wrong colours.",
                        p.item.rel
                    ));
                }
            } else if matches!(slot.code, tag_code::IMPORT_ASSETS | tag_code::IMPORT_ASSETS2) {
                if let Some(kept) = filter_import_slot(&slot, &resolved, &moved_outside) {
                    gen_tags.push(kept);
                }
            } else if !is_dropped_child_header_tag(slot.code) {
                if slot.code == tag_code::EXPORT_ASSETS {
                    record_slot_export_names(
                        &slot,
                        &p.item.rel,
                        &mut seen_export_owners,
                        Some(&mut warnings),
                    );
                }
                gen_tags.push(slot);
            }
        }

        let mut frame_count = inner_slots
            .iter()
            .filter(|s| s.code == tag_code::SHOW_FRAME)
            .count() as u16;
        if frame_count == 0 {
            inner_slots.push(TagSlot::new_parsed(alloc_slot(), TypedTag::ShowFrame));
            frame_count = 1;
        }
        inner_slots.push(TagSlot::new_parsed(alloc_slot(), TypedTag::End));

        gen_tags.push(TagSlot::new_parsed(
            alloc_slot(),
            TypedTag::DefineSprite(DefineSpriteTag {
                id: sprite_id,
                frame_count,
                sub_tags: inner_slots,
                sub_tags_dirty: true,
                trailing_bytes: None,
            }),
        ));

        let linkage = format!("__famS{}", embed_seq0 + 1);
        gen_tags.push(TagSlot::new_parsed(
            alloc_slot(),
            TypedTag::ExportAssets(ExportAssetsTag {
                exports: vec![AssetExport {
                    id: sprite_id,
                    name: SwfString::from_utf8(&linkage),
                }],
            }),
        ));

        let (plain, wild) = collect_item_keys(p);
        for k in plain {
            table.push_str(&format!(
                "_global.__famPack.T[{}] = {};\n",
                quote_as_str(&format!("f:{k}")),
                quote_as_str(&linkage)
            ));
        }
        for w in wild {
            table.push_str(&format!(
                "_global.__famPack.W.push([{}, {}]);\n",
                quote_as_str(&w),
                quote_as_str(&linkage)
            ));
        }
        embedded += 1;
    }

    // Finally process the entry file itself: link any ImportAssets satisfied by embedded children
    let mut entry_resolved: FxHashMap<CharacterId, CharacterId> = FxHashMap::default();
    for (url, list) in &entry_imports {
        if let Some(Some(dep_idx)) = lookup_by_url_suffix(url, &key_to_child) {
            for &(local_id, ref sym_name) in list {
                if let Some(&remote_id) = children[*dep_idx].exports.get(sym_name) {
                    entry_resolved.insert(local_id, remote_id);
                }
            }
        }
    }
    total_linked += entry_resolved.len();
    if !entry_resolved.is_empty() {
        remap_container_character_ids(&mut entry, &entry_resolved)?;
    }

    let entry_ver = entry.header.version;
    total_hooks += rewrite_button_and_clip_actions(&mut entry, entry_ver);
    let entry_raw_buf = entry.raw.clone();
    let (entry_tl_ok, entry_tl_hooks) =
        rewrite_avm1_timeline_slots(&mut entry.tags, entry_raw_buf.as_slice(), entry_ver);
    total_hooks += entry_tl_hooks;
    if !entry_tl_ok {
        warnings.push(format!(
            "{entry_name}: some frame scripts could not be rewritten; loads in them still read from disk."
        ));
    }

    // Trim or remove resolved ImportAssets tags on entry
    let empty_moved = FxHashMap::default();
    let mut retained_entry_tags = Vec::with_capacity(entry.tags.len());
    for slot in entry.tags.drain(..) {
        if matches!(slot.code, tag_code::IMPORT_ASSETS | tag_code::IMPORT_ASSETS2) {
            if let Some(kept) = filter_import_slot(&slot, &entry_resolved, &empty_moved) {
                retained_entry_tags.push(kept);
            }
        } else {
            retained_entry_tags.push(slot);
        }
    }
    entry.tags = retained_entry_tags;

    if !old_rules.is_empty() {
        let preview: Vec<&str> = old_rules.iter().take(6).map(String::as_str).collect();
        warnings.push(format!(
            "{} embedded files were published for older script rules than the entry file (SWF 6 against SWF {}): {}{}. Their scripts now run under the entry file's rules (case sensitivity, undefined values), which can change their behaviour.",
            old_rules.len(),
            entry_ver,
            preview.join(", "),
            if old_rules.len() > 6 { " …" } else { "" }
        ));
    }

    // Bump entry SWF version across compatible >=7 children so SWF 8/9+ tags (DefineShape4,
    // PlaceObject3, DefineFont3) are parsed natively by Flash Player 32.
    if max_compat_ver > entry.header.version {
        entry.header.version = max_compat_ver;
    }
    let effective_entry_ver = entry.header.version;

    // Emit pack.as runtime as a Frame-1 `DoInitAction(59)` on a dedicated empty boot sprite at
    // the very front of `gen_tags` so `_global.__famPack` and `_global.__famLoad` execute BEFORE
    // all child & entry `DoInitAction(59)` class initializers and all `DoAction(12)` scripts!
    if next_id_u32 > 65_535 {
        return Err(AuthorError::InvalidSpec(
            "the game uses more than 65535 symbols; the files cannot share one SWF".to_owned(),
        ));
    }
    let boot_sprite_id = CharacterId(next_id_u32 as u16);
    next_id_u32 += 1;
    let _ = next_id_u32;

    let pack_rt_src = format!(
        "{}\n{table}",
        pack_tpl
            .replace("__FAM_TABLE__", "{}")
            .replace("__FAM_WILD__", "[]")
    );
    let pack_actions = compile_as2_actions(&pack_rt_src, effective_entry_ver, "fam_pack")?;
    let mut boot_tags = vec![
        TagSlot::new_parsed(
            alloc_slot(),
            TypedTag::DefineSprite(DefineSpriteTag {
                id: boot_sprite_id,
                frame_count: 1,
                sub_tags: vec![
                    TagSlot::new_parsed(alloc_slot(), TypedTag::ShowFrame),
                    TagSlot::new_parsed(alloc_slot(), TypedTag::End),
                ],
                sub_tags_dirty: true,
                trailing_bytes: None,
            }),
        ),
        TagSlot::new_parsed(
            alloc_slot(),
            TypedTag::DoInitAction(DoInitActionTag {
                sprite_id: boot_sprite_id,
                actions: PayloadSlice::from_owned(pack_actions),
            }),
        ),
    ];

    let insert_at = head_end_index(&entry);
    // If any child SWF imported symbols exported by `entry.swf`, hoist those entry definitions
    // (and their transitive dependencies) ahead of `gen_tags` to preserve SWF Define-Before-Use!
    let hoisted_entry_defs = if !entry_ids_used_by_children.is_empty() {
        extract_entry_defs_needed_by_children(&mut entry.tags, insert_at, &entry_ids_used_by_children)
    } else {
        Vec::new()
    };

    boot_tags.extend(hoisted_entry_defs);
    boot_tags.extend(gen_tags);
    entry.tags.splice(insert_at..insert_at, boot_tags);

    let (out_bytes, _) = emit_swf(
        &entry,
        &EmitOptions {
            target_compression: Some(Compression::Zlib),
            preserve_trailing_bytes: true,
            ..EmitOptions::default()
        },
    )?;
    crate::output::write_atomic(Path::new(&req.out_path), &out_bytes).map_err(|e| {
        AuthorError::Io {
            path: req.out_path.clone(),
            detail: e.to_string(),
        }
    })?;

    Ok(HostCombineSwfOutput {
        out_path: req.out_path.clone(),
        bytes_written: out_bytes.len(),
        is_as3: false,
        embedded,
        hooks: total_hooks,
        imports_linked: total_linked,
        skipped,
        warnings,
    })
}

fn lookup_by_url_suffix<'a, V>(url: &str, map: &'a FxHashMap<String, V>) -> Option<&'a V> {
    let norm = norm_url(url);
    let mut cur = norm.as_str();
    loop {
        if let Some(v) = map.get(cur) {
            return Some(v);
        }
        match cur.find('/') {
            Some(pos) => cur = &cur[pos + 1..],
            None => return None,
        }
    }
}

fn extract_imports(container: &SwfContainer) -> Vec<(String, Vec<(CharacterId, String)>)> {
    let mut out: Vec<(String, Vec<(CharacterId, String)>)> = Vec::new();
    for slot in &container.tags {
        if let TagPayload::Parsed(ref typed) = slot.payload {
            if let TypedTag::ImportAssets(ref imp) = &**typed {
                let url = imp.url.as_str().to_owned();
                let entries: Vec<(CharacterId, String)> = imp
                    .imports
                    .iter()
                    .map(|a| (a.id, a.name.as_str().to_owned()))
                    .collect();
                if let Some((_, existing)) = out.iter_mut().find(|(u, _)| u == &url) {
                    existing.extend(entries);
                } else {
                    out.push((url, entries));
                }
            }
        }
    }
    out
}

fn max_import_char_id(imports: &[(String, Vec<(CharacterId, String)>)]) -> u16 {
    imports
        .iter()
        .flat_map(|(_, list)| list.iter().map(|(cid, _)| cid.0))
        .max()
        .unwrap_or(0)
}

fn extract_export_ids(container: &SwfContainer) -> FxHashMap<String, CharacterId> {
    let mut out = FxHashMap::default();
    for slot in &container.tags {
        if let TagPayload::Parsed(ref typed) = slot.payload {
            if let TypedTag::ExportAssets(ref exp) = &**typed {
                for a in &exp.exports {
                    out.insert(a.name.as_str().to_owned(), a.id);
                }
            }
        }
    }
    out
}

fn record_export_names(
    container: &SwfContainer,
    file_label: &str,
    seen: &mut FxHashMap<String, String>,
    mut warnings: Option<&mut Vec<String>>,
) {
    for slot in &container.tags {
        record_slot_export_names(slot, file_label, seen, warnings.as_deref_mut());
    }
}

fn record_slot_export_names(
    slot: &TagSlot,
    file_label: &str,
    seen: &mut FxHashMap<String, String>,
    mut warnings: Option<&mut Vec<String>>,
) {
    if let TagPayload::Parsed(ref typed) = slot.payload {
        if let TypedTag::ExportAssets(ref exp) = &**typed {
            for a in &exp.exports {
                let name = a.name.as_str();
                if let Some(first_owner) = seen.get(name) {
                    if first_owner != file_label && !name.starts_with("__Packages") {
                        if let Some(ref mut w) = warnings {
                            if w.len() < 12 {
                                w.push(format!(
                                    "Library symbol \"{name}\" exists in both {first_owner} and {file_label}; in one movie only one of them can carry that name."
                                ));
                            }
                        }
                    }
                } else {
                    seen.insert(name.to_owned(), file_label.to_owned());
                }
            }
        }
    }
}

fn filter_import_slot(
    slot: &TagSlot,
    resolved: &FxHashMap<CharacterId, CharacterId>,
    moved_outside: &FxHashMap<CharacterId, CharacterId>,
) -> Option<TagSlot> {
    let TagPayload::Parsed(ref typed) = slot.payload else {
        return Some(slot.clone());
    };
    let TypedTag::ImportAssets(ref imp) = &**typed else {
        return Some(slot.clone());
    };
    let mut kept = Vec::new();
    for a in &imp.imports {
        if !resolved.contains_key(&a.id) {
            let new_id = moved_outside.get(&a.id).copied().unwrap_or(a.id);
            kept.push(AssetExport {
                id: new_id,
                name: a.name.clone(),
            });
        }
    }
    if kept.is_empty() {
        None
    } else {
        Some(TagSlot::new_parsed(
            slot.slot_id,
            TypedTag::ImportAssets(ImportAssetsTag {
                is_v2: imp.is_v2,
                url: imp.url.clone(),
                v2_reserved: imp.v2_reserved,
                imports: kept,
            }),
        ))
    }
}

fn collect_all_defined_ids(container: &SwfContainer) -> BTreeSet<CharacterId> {
    let mut ids = BTreeSet::new();
    fn visit(slots: &[TagSlot], ids: &mut BTreeSet<CharacterId>) {
        for slot in slots {
            for cid in slot.defined_ids() {
                if !cid.is_stage() {
                    ids.insert(cid);
                }
            }
            if let TagPayload::Parsed(ref typed) = slot.payload {
                if let TypedTag::DefineSprite(ref sp) = &**typed {
                    visit(&sp.sub_tags, ids);
                }
            }
        }
    }
    visit(&container.tags, &mut ids);
    ids
}

fn extract_entry_defs_needed_by_children(
    entry_tags: &mut Vec<TagSlot>,
    insert_at: usize,
    seeds: &FxHashSet<CharacterId>,
) -> Vec<TagSlot> {
    if insert_at >= entry_tags.len() || seeds.is_empty() {
        return Vec::new();
    }
    let mut needed: FxHashSet<CharacterId> = seeds.clone();
    loop {
        let before = needed.len();
        for slot in &entry_tags[insert_at..] {
            let defines_needed = slot.defined_ids().iter().any(|id| needed.contains(id));
            if defines_needed {
                for r in slot
                    .referenced_ids()
                    .into_iter()
                    .chain(slot.shape_bitmap_refs().iter().copied())
                {
                    if !r.is_stage() {
                        needed.insert(r);
                    }
                }
            }
        }
        if needed.len() == before {
            break;
        }
    }

    let mut extracted = Vec::new();
    let mut kept_tail = Vec::with_capacity(entry_tags.len() - insert_at);
    for slot in entry_tags.drain(insert_at..) {
        let is_needed_def = slot.cluster_id.is_none()
            && (slot.defined_ids().iter().any(|id| needed.contains(id))
                || matches!(
                    &slot.payload,
                    TagPayload::Parsed(t) if matches!(
                        &**t,
                        TypedTag::DefineScalingGrid(sg) if needed.contains(&sg.character_id)
                    ) || matches!(
                        &**t,
                        TypedTag::DoInitAction(ia) if needed.contains(&ia.sprite_id)
                    ) || matches!(
                        &**t,
                        TypedTag::DefineFontInfo(fi) if needed.contains(&fi.font_id)
                    ) || matches!(
                        &**t,
                        TypedTag::DefineFontAlignZones(fa) if needed.contains(&fa.font_id)
                    ) || matches!(
                        &**t,
                        TypedTag::DefineFontName(fnm) if needed.contains(&fnm.font_id)
                    ) || matches!(
                        &**t,
                        TypedTag::CsmTextSettings(cs) if needed.contains(&cs.text_id)
                    ) || matches!(
                        &**t,
                        TypedTag::DefineButtonCxform(bc) if needed.contains(&bc.button_id)
                    ) || matches!(
                        &**t,
                        TypedTag::DefineButtonSound(bs) if needed.contains(&bs.button_id)
                    )
                ));
        if is_needed_def {
            extracted.push(slot);
        } else {
            kept_tail.push(slot);
        }
    }
    entry_tags.extend(kept_tail);
    extracted
}

fn is_sprite_timeline_tag(code: u16) -> bool {
    matches!(
        code,
        tag_code::SHOW_FRAME
            | tag_code::PLACE_OBJECT
            | tag_code::REMOVE_OBJECT
            | tag_code::DO_ACTION
            | tag_code::START_SOUND
            | tag_code::SOUND_STREAM_HEAD
            | tag_code::SOUND_STREAM_BLOCK
            | tag_code::PLACE_OBJECT2
            | tag_code::REMOVE_OBJECT2
            | tag_code::FRAME_LABEL
            | tag_code::SOUND_STREAM_HEAD2
            | tag_code::VIDEO_FRAME
            | tag_code::PLACE_OBJECT3
            | tag_code::START_SOUND2
            | 94
    )
}

fn is_avm1_code_tag(code: u16) -> bool {
    code == tag_code::DO_ACTION
        || code == tag_code::DO_INIT_ACTION
        || (code > 94 && code != FAM_META_TAG_CODE)
}

fn is_dropped_child_header_tag(code: u16) -> bool {
    matches!(
        code,
        tag_code::END
            | tag_code::SET_BACKGROUND_COLOR
            | tag_code::PROTECT
            | tag_code::ENABLE_DEBUGGER
            | tag_code::ENABLE_DEBUGGER2
            | tag_code::SCRIPT_LIMITS
            | tag_code::FILE_ATTRIBUTES
            | tag_code::METADATA
            | tag_code::DEFINE_SCENE_AND_FRAME_LABEL_DATA
            | FAM_META_TAG_CODE
    )
}

/// Converts any zero-copy `ByteSpan` references inside `slot` into self-contained owned buffers so
/// `slot` can be safely spliced into a different `SwfContainer`.
fn detach_slot_from_raw(
    slot: &mut TagSlot,
    raw: &[u8],
    swf_version: u8,
) -> Result<(), AuthorError> {
    slot.origin = None;
    slot.dirty = true;
    match &mut slot.payload {
        TagPayload::Opaque { span, owned, .. } => {
            if owned.is_none() {
                let bytes: Arc<[u8]> = Arc::from(span.slice(raw));
                *owned = Some(bytes);
                *span = ByteSpan::EMPTY;
            }
        }
        TagPayload::Parsed(ref mut arc_typed) => {
            let mut cloned = (**arc_typed).clone();
            detach_typed_tag(&mut cloned, raw, swf_version)?;
            *arc_typed = Arc::new(cloned);
        }
    }
    Ok(())
}

fn detach_payload_slice(ps: &mut PayloadSlice, raw: &[u8]) {
    if matches!(ps, PayloadSlice::Span(_)) {
        *ps = PayloadSlice::from_owned(ps.as_slice(raw).to_vec());
    }
}

fn detach_typed_tag(
    tag: &mut TypedTag,
    raw: &[u8],
    swf_version: u8,
) -> Result<(), AuthorError> {
    match tag {
        TypedTag::PlaceObject2(p) => {
            if let Some(ref mut ca) = p.clip_actions {
                for rec in &mut ca.records {
                    detach_payload_slice(&mut rec.action_bytes, raw);
                }
            }
        }
        TypedTag::PlaceObject3(p) => {
            if let Some(ref mut ca) = p.clip_actions {
                for rec in &mut ca.records {
                    detach_payload_slice(&mut rec.action_bytes, raw);
                }
            }
        }
        TypedTag::PlaceObject4(p4) => {
            if let Some(ref mut ca) = p4.base.clip_actions {
                for rec in &mut ca.records {
                    detach_payload_slice(&mut rec.action_bytes, raw);
                }
            }
            if let Some(ref mut amf) = p4.amf_data {
                detach_payload_slice(amf, raw);
            }
        }
        TypedTag::DefineShape(s) => detach_payload_slice(&mut s.shape_with_style, raw),
        TypedTag::DefineMorphShape(m) => detach_payload_slice(&mut m.morph_data, raw),
        TypedTag::DefineFont(f) => detach_payload_slice(&mut f.glyph_shapes_data, raw),
        TypedTag::DefineFont2(f) => detach_payload_slice(&mut f.glyph_shapes_data, raw),
        TypedTag::DefineSprite(sp) => {
            for sub in &mut sp.sub_tags {
                detach_slot_from_raw(sub, raw, swf_version)?;
            }
            if let Some(ref mut tb) = sp.trailing_bytes {
                detach_payload_slice(tb, raw);
            }
            sp.sub_tags_dirty = true;
        }
        TypedTag::DefineButton(b) => detach_payload_slice(&mut b.actions, raw),
        TypedTag::DefineButton2(b) => {
            for ca in &mut b.actions {
                detach_payload_slice(&mut ca.action_bytes, raw);
            }
        }
        TypedTag::DefineBinaryData(b) => detach_payload_slice(&mut b.data, raw),
        TypedTag::JpegTables(ps) | TypedTag::DoAction(ps) | TypedTag::DoAbc(ps) => {
            detach_payload_slice(ps, raw);
        }
        TypedTag::DefineBits(b) => detach_payload_slice(&mut b.jpeg_data, raw),
        TypedTag::DefineBitsJpeg2(b) => detach_payload_slice(&mut b.image_data, raw),
        TypedTag::DefineBitsJpeg3(b) => {
            detach_payload_slice(&mut b.image_data, raw);
            detach_payload_slice(&mut b.bitmap_alpha_data, raw);
        }
        TypedTag::DefineBitsJpeg4(b) => {
            detach_payload_slice(&mut b.image_data, raw);
            detach_payload_slice(&mut b.bitmap_alpha_data, raw);
        }
        TypedTag::DefineBitsLossless(b) => detach_payload_slice(&mut b.zlib_bitmap_data, raw),
        TypedTag::DoInitAction(d) => detach_payload_slice(&mut d.actions, raw),
        TypedTag::DoAbc2(d) => detach_payload_slice(&mut d.abc_data, raw),
        _ => {}
    }
    Ok(())
}

/// Single-pass `CharacterId` remapper across all Tier-1 tags, `DefineShape` / `DefineMorphShape`
/// bitmap fill references, recursive `DefineSprite` timelines, and Tier-2 opaque character tags.
fn remap_container_character_ids(
    container: &mut SwfContainer,
    id_map: &FxHashMap<CharacterId, CharacterId>,
) -> Result<(), AuthorError> {
    if id_map.is_empty() {
        return Ok(());
    }
    let raw = container.raw.clone();
    remap_slots_character_ids(&mut container.tags, raw.as_slice(), id_map)
}

/// Remaps `CharacterId` fields inside known Tier-2 opaque tags strictly by their exact
/// SWF v19 byte offsets (never blindly overwriting `[0..2]` on tags such as `PlaceObject4`).
fn remap_opaque_tag_bytes(
    code: u16,
    bytes: &[u8],
    id_map: &FxHashMap<CharacterId, CharacterId>,
) -> Option<Vec<u8>> {
    match code {
        tag_code::DEFINE_SOUND
        | tag_code::DEFINE_VIDEO_STREAM
        | tag_code::DEFINE_FONT4
        | tag_code::DEFINE_VIDEO
        | tag_code::DEFINE_TEXT_FORMAT
        | tag_code::START_SOUND
        | tag_code::VIDEO_FRAME
        | tag_code::FREE_CHARACTER
        | tag_code::NAME_CHARACTER => {
            if bytes.len() < 2 {
                return None;
            }
            let old_id = CharacterId(u16::from_le_bytes([bytes[0], bytes[1]]));
            let &new_id = id_map.get(&old_id)?;
            if new_id == old_id {
                return None;
            }
            let mut patched = bytes.to_vec();
            patched[0..2].copy_from_slice(&new_id.0.to_le_bytes());
            Some(patched)
        }
        // PlaceObject4 (94): flags(u16) at [0..2], depth(u16) at [2..4], character_id(u16) at [4..6]
        94 => {
            if bytes.len() < 6 {
                return None;
            }
            let flags = u16::from_le_bytes([bytes[0], bytes[1]]);
            if (flags & 0x02) == 0 {
                return None;
            }
            let old_id = CharacterId(u16::from_le_bytes([bytes[4], bytes[5]]));
            let &new_id = id_map.get(&old_id)?;
            if new_id == old_id {
                return None;
            }
            let mut patched = bytes.to_vec();
            patched[4..6].copy_from_slice(&new_id.0.to_le_bytes());
            Some(patched)
        }
        _ => None,
    }
}

fn remap_slots_character_ids(
    slots: &mut [TagSlot],
    raw: &[u8],
    id_map: &FxHashMap<CharacterId, CharacterId>,
) -> Result<(), AuthorError> {
    let map_cid = |cid: &mut CharacterId| -> bool {
        if let Some(&new_id) = id_map.get(cid) {
            if new_id != *cid {
                *cid = new_id;
                return true;
            }
        }
        false
    };

    for slot in slots {
        match &slot.payload {
            TagPayload::Opaque {
                span,
                owned,
                defined_id,
                referenced_ids,
            } => {
                let needs_remap = defined_id.is_some_and(|id| id_map.contains_key(&id))
                    || referenced_ids.iter().any(|id| id_map.contains_key(id));
                if needs_remap {
                    let bytes_slice = match owned {
                        Some(b) => b.as_ref(),
                        None => span.slice(raw),
                    };
                    if let Some(patched) = remap_opaque_tag_bytes(slot.code, bytes_slice, id_map) {
                        slot.set_opaque_bytes(slot.code, patched);
                    }
                }
            }
            TagPayload::Parsed(arc_typed) => {
                let mut cloned = (**arc_typed).clone();
                let mut changed = false;

                match &mut cloned {
                    TypedTag::PlaceObject(p) => changed |= map_cid(&mut p.character_id),
                    TypedTag::RemoveObject(r) => changed |= map_cid(&mut r.character_id),
                    TypedTag::PlaceObject2(p) => {
                        if let Some(ref mut cid) = p.character_id {
                            changed |= map_cid(cid);
                        }
                    }
                    TypedTag::PlaceObject3(p)
                    | TypedTag::PlaceObject4(afdec_swf::tag::PlaceObject4Tag { base: p, .. }) => {
                        if let Some(ref mut cid) = p.character_id {
                            changed |= map_cid(cid);
                        }
                    }
                    TypedTag::DefineShape(s) => {
                        changed |= map_cid(&mut s.id);
                        let bytes = s.shape_with_style.as_slice(raw);
                        if let Ok(mut sw) = decode_shape_with_style(bytes, s.version) {
                            if remap_swf_shape_bitmaps(&mut sw, id_map) {
                                if let Ok(reencoded) = encode_shape_with_style(&sw, s.version) {
                                    s.initial_bitmap_refs = collect_shape_bitmap_refs(&sw);
                                    s.shape_with_style = PayloadSlice::from_owned(reencoded);
                                    changed = true;
                                }
                            }
                        }
                    }
                    TypedTag::DefineMorphShape(m) => {
                        changed |= map_cid(&mut m.id);
                        let bytes = m.morph_data.as_slice(raw);
                        if let Ok(mut md) =
                            decode_morph_shape_data(bytes, m.end_edges_offset, m.is_v2)
                        {
                            if remap_morph_shape_bitmaps(&mut md, id_map) {
                                if let Ok((reencoded, new_end_off)) =
                                    encode_morph_shape_data(&md, m.is_v2)
                                {
                                    m.initial_bitmap_refs = collect_morph_bitmap_refs(&md);
                                    m.end_edges_offset = new_end_off;
                                    m.morph_data = PayloadSlice::from_owned(reencoded);
                                    changed = true;
                                }
                            }
                        }
                    }
                    TypedTag::DefineScalingGrid(g) => changed |= map_cid(&mut g.character_id),
                    TypedTag::DefineText(t) => {
                        changed |= map_cid(&mut t.id);
                        for rec in &mut t.records {
                            if let Some(ref mut fid) = rec.font_id {
                                changed |= map_cid(fid);
                            }
                        }
                    }
                    TypedTag::DefineEditText(t) => {
                        changed |= map_cid(&mut t.id);
                        if let Some(ref mut fid) = t.font_id {
                            changed |= map_cid(fid);
                        }
                    }
                    TypedTag::DefineFont(f) => changed |= map_cid(&mut f.id),
                    TypedTag::DefineFontInfo(f) => changed |= map_cid(&mut f.font_id),
                    TypedTag::DefineFont2(f) => changed |= map_cid(&mut f.id),
                    TypedTag::DefineFontAlignZones(f) => changed |= map_cid(&mut f.font_id),
                    TypedTag::CsmTextSettings(c) => changed |= map_cid(&mut c.text_id),
                    TypedTag::DefineFontName(f) => changed |= map_cid(&mut f.font_id),
                    TypedTag::DefineSprite(sp) => {
                        changed |= map_cid(&mut sp.id);
                        remap_slots_character_ids(&mut sp.sub_tags, raw, id_map)?;
                        if sp.sub_tags.iter().any(|st| st.dirty) {
                            sp.sub_tags_dirty = true;
                            changed = true;
                        }
                    }
                    TypedTag::DefineButton(b) => {
                        changed |= map_cid(&mut b.id);
                        for ch in &mut b.characters {
                            changed |= map_cid(&mut ch.character_id);
                        }
                    }
                    TypedTag::DefineButton2(b) => {
                        changed |= map_cid(&mut b.id);
                        for ch in &mut b.characters {
                            changed |= map_cid(&mut ch.character_id);
                        }
                    }
                    TypedTag::DefineButtonCxform(b) => changed |= map_cid(&mut b.button_id),
                    TypedTag::DefineButtonSound(b) => {
                        changed |= map_cid(&mut b.button_id);
                        for snd_opt in [
                            &mut b.over_up_to_idle,
                            &mut b.idle_to_over_up,
                            &mut b.over_up_to_over_down,
                            &mut b.over_down_to_over_up,
                        ]
                        .into_iter()
                        .flatten()
                        {
                            changed |= map_cid(&mut snd_opt.0);
                        }
                    }
                    TypedTag::ExportAssets(e) => {
                        for ex in &mut e.exports {
                            changed |= map_cid(&mut ex.id);
                        }
                    }
                    TypedTag::SymbolClass(sc) => {
                        for sym in &mut sc.symbols {
                            if !sym.id.is_stage() {
                                changed |= map_cid(&mut sym.id);
                            }
                        }
                    }
                    TypedTag::DefineBinaryData(b) => changed |= map_cid(&mut b.id),
                    TypedTag::DefineBits(b) => changed |= map_cid(&mut b.id),
                    TypedTag::DefineBitsJpeg2(b) => changed |= map_cid(&mut b.id),
                    TypedTag::DefineBitsJpeg3(b) => changed |= map_cid(&mut b.id),
                    TypedTag::DefineBitsJpeg4(b) => changed |= map_cid(&mut b.id),
                    TypedTag::DefineBitsLossless(b) => changed |= map_cid(&mut b.id),
                    TypedTag::DoInitAction(d) => changed |= map_cid(&mut d.sprite_id),
                    _ => {}
                }

                if changed {
                    slot.set_parsed(cloned);
                }
            }
        }
    }
    Ok(())
}

fn remap_swf_shape_bitmaps(
    sw: &mut afdec_vg::SwfShapeWithStyle,
    id_map: &FxHashMap<CharacterId, CharacterId>,
) -> bool {
    let mut touched = false;
    let mut fix_fill = |f: &mut SwfFillStyle| {
        if let SwfFillStyle::Bitmap {
            ref mut bitmap_id, ..
        } = f
        {
            if let Some(&new_id) = id_map.get(bitmap_id) {
                if new_id != *bitmap_id {
                    *bitmap_id = new_id;
                    touched = true;
                }
            }
        }
    };
    for f in &mut sw.fill_styles {
        fix_fill(f);
    }
    for l in &mut sw.line_styles {
        fix_fill(&mut l.fill);
    }
    for rec in &mut sw.records {
        if let ShapeRecord::StyleChange(ref mut sc) = rec {
            if let Some((ref mut fills, ref mut lines)) = sc.new_styles {
                for f in fills {
                    fix_fill(f);
                }
                for l in lines {
                    fix_fill(&mut l.fill);
                }
            }
        }
    }
    touched
}

fn remap_morph_shape_bitmaps(
    md: &mut afdec_vg::SwfMorphShapeData,
    id_map: &FxHashMap<CharacterId, CharacterId>,
) -> bool {
    let mut touched = false;
    let mut fix_fill = |f: &mut MorphFillStyle| {
        if let MorphFillStyle::Bitmap {
            ref mut bitmap_id, ..
        } = f
        {
            if let Some(&new_id) = id_map.get(bitmap_id) {
                if new_id != *bitmap_id {
                    *bitmap_id = new_id;
                    touched = true;
                }
            }
        }
    };
    for f in &mut md.fill_styles {
        fix_fill(f);
    }
    for l in &mut md.line_styles {
        fix_fill(&mut l.fill);
    }
    touched
}

// ============================================================================
// Obfuscation-Safe AVM1 Bytecode Rewriter (`GetURL2`, `GetURL(_levelN)`, `_levelN`)
// ============================================================================

fn rewrite_button_and_clip_actions(container: &mut SwfContainer, swf_version: u8) -> usize {
    let raw = container.raw.clone();
    rewrite_slots_button_and_clip_actions(&mut container.tags, raw.as_slice(), swf_version)
}

fn rewrite_slots_button_and_clip_actions(
    slots: &mut [TagSlot],
    raw: &[u8],
    swf_version: u8,
) -> usize {
    let mut sites = 0usize;
    for slot in slots {
        let TagPayload::Parsed(ref arc_typed) = slot.payload else {
            continue;
        };
        match &**arc_typed {
            TypedTag::DefineSprite(sp) => {
                let mut cloned_sp = sp.clone();
                let before = sites;
                sites += rewrite_slots_button_and_clip_actions(
                    &mut cloned_sp.sub_tags,
                    raw,
                    swf_version,
                );
                if sites != before || cloned_sp.sub_tags.iter().any(|s| s.dirty) {
                    cloned_sp.sub_tags_dirty = true;
                    slot.set_parsed(TypedTag::DefineSprite(cloned_sp));
                }
            }
            TypedTag::DefineButton(b) => {
                let old = b.actions.as_slice(raw);
                if !old.is_empty() {
                    if let Some((new_bytes, h)) = rewrite_avm1_single_block(old, swf_version) {
                        sites += h;
                        let mut nb: DefineButtonTag = b.clone();
                        nb.actions = PayloadSlice::from_owned(new_bytes);
                        slot.set_parsed(TypedTag::DefineButton(nb));
                    }
                }
            }
            TypedTag::DefineButton2(b) => {
                let mut changed = false;
                let mut new_conds: Vec<ButtonCondAction> = Vec::with_capacity(b.actions.len());
                for ca in &b.actions {
                    let old = ca.action_bytes.as_slice(raw);
                    if let Some((new_bytes, h)) = rewrite_avm1_single_block(old, swf_version) {
                        sites += h;
                        changed = true;
                        new_conds.push(ButtonCondAction {
                            conditions: ca.conditions,
                            action_bytes: PayloadSlice::from_owned(new_bytes),
                        });
                    } else {
                        new_conds.push(ca.clone());
                    }
                }
                if changed {
                    let mut nb: DefineButton2Tag = b.clone();
                    nb.actions = new_conds;
                    slot.set_parsed(TypedTag::DefineButton2(nb));
                }
            }
            TypedTag::PlaceObject2(p) if p.clip_actions.is_some() => {
                let mut np = p.clone();
                if let Some(ref mut ca) = np.clip_actions {
                    if rewrite_clip_records(&mut ca.records, raw, swf_version, &mut sites) {
                        slot.set_parsed(TypedTag::PlaceObject2(np));
                    }
                }
            }
            TypedTag::PlaceObject3(p) if p.clip_actions.is_some() => {
                let mut np = p.clone();
                if let Some(ref mut ca) = np.clip_actions {
                    if rewrite_clip_records(&mut ca.records, raw, swf_version, &mut sites) {
                        slot.set_parsed(TypedTag::PlaceObject3(np));
                    }
                }
            }
            TypedTag::PlaceObject4(p4) if p4.base.clip_actions.is_some() => {
                let mut np4 = p4.clone();
                if let Some(ref mut ca) = np4.base.clip_actions {
                    if rewrite_clip_records(&mut ca.records, raw, swf_version, &mut sites) {
                        slot.set_parsed(TypedTag::PlaceObject4(np4));
                    }
                }
            }
            _ => {}
        }
    }
    sites
}

fn rewrite_clip_records(
    records: &mut [ClipActionRecord],
    raw: &[u8],
    swf_version: u8,
    sites: &mut usize,
) -> bool {
    let mut changed = false;
    for rec in records {
        let old = rec.action_bytes.as_slice(raw);
        if let Some((new_bytes, h)) = rewrite_avm1_single_block(old, swf_version) {
            *sites += h;
            rec.action_bytes = PayloadSlice::from_owned(new_bytes);
            changed = true;
        }
    }
    changed
}

fn rewrite_avm1_single_block(src: &[u8], swf_version: u8) -> Option<(Vec<u8>, usize)> {
    let mut hooks = 0usize;
    let res = rewrite_avm1_region(src, &[0], &[], &|_| true, &mut hooks, swf_version)?;
    Some((res.0, hooks))
}

/// Rewrites AVM1 `DoAction`, `DoInitAction`, and cross-tag protector code slots on a timeline
/// (recursing into nested `DefineSprite`s first).
fn rewrite_avm1_timeline_slots(
    slots: &mut [TagSlot],
    raw: &[u8],
    swf_version: u8,
) -> (bool, usize) {
    let mut all_ok = true;
    let mut total_hooks = 0usize;

    for slot in slots.iter_mut() {
        if let TagPayload::Parsed(ref arc_typed) = slot.payload {
            if let TypedTag::DefineSprite(ref sp) = &**arc_typed {
                let mut cloned_sp = sp.clone();
                let (sub_ok, sub_hooks) =
                    rewrite_avm1_timeline_slots(&mut cloned_sp.sub_tags, raw, swf_version);
                all_ok &= sub_ok;
                total_hooks += sub_hooks;
                if sub_hooks > 0 || cloned_sp.sub_tags.iter().any(|s| s.dirty) {
                    cloned_sp.sub_tags_dirty = true;
                    slot.set_parsed(TypedTag::DefineSprite(cloned_sp));
                }
            }
        }
    }

    let has_frame_code = slots
        .iter()
        .any(|s| matches!(s.code, tag_code::DO_ACTION | tag_code::DO_INIT_ACTION));
    if !has_frame_code {
        return (all_ok, total_hooks);
    }

    // Serialize timeline tags into a contiguous wire buffer so cross-tag jumps into Tag 253+ relocate accurately
    let mut region_buf: Vec<u8> = Vec::new();
    let mut slot_spans: Vec<(usize, usize, usize, bool)> = Vec::with_capacity(slots.len()); // (start, hdr_plus_prefix, end, is_code)
    let mut fixed_ranges: Vec<(usize, usize)> = Vec::with_capacity(slots.len());
    let mut entries: Vec<usize> = Vec::new();

    for slot in slots.iter() {
        let start = region_buf.len();
        let mut body_buf = Vec::new();
        match &slot.payload {
            TagPayload::Opaque { span, owned, .. } => match owned {
                Some(b) => body_buf.extend_from_slice(b),
                None => body_buf.extend_from_slice(span.slice(raw)),
            },
            TagPayload::Parsed(typed) => {
                if encode_typed_tag_body(typed, raw, swf_version, &mut body_buf).is_err() {
                    return (false, total_hooks);
                }
            }
        }
        if write_record_header(
            &mut region_buf,
            slot.code,
            body_buf.len(),
            slot.header_encoding,
        )
        .is_err()
        {
            return (false, total_hooks);
        }
        let hdr_len = region_buf.len() - start;
        region_buf.extend_from_slice(&body_buf);
        let end = region_buf.len();
        let prefix = hdr_len + if slot.code == tag_code::DO_INIT_ACTION { 2 } else { 0 };
        let is_code = is_avm1_code_tag(slot.code);
        slot_spans.push((start, prefix, end, is_code));
        fixed_ranges.push((start, prefix.min(end - start)));
        if matches!(slot.code, tag_code::DO_ACTION | tag_code::DO_INIT_ACTION)
            && start + prefix <= end
        {
            entries.push(start + prefix);
        }
    }

    let editable = |off: usize| -> bool {
        let idx = match slot_spans.binary_search_by(|&(s, _, _, _)| s.cmp(&off)) {
            Ok(i) => i,
            Err(0) => return false,
            Err(i) => i - 1,
        };
        let (s, pre, e, is_code) = slot_spans[idx];
        is_code && off >= s + pre && off < e
    };

    let mut local_hooks = 0usize;
    let Some((new_buf, offset_map)) = rewrite_avm1_region(
        &region_buf,
        &entries,
        &fixed_ranges,
        &editable,
        &mut local_hooks,
        swf_version,
    ) else {
        return (all_ok, total_hooks);
    };

    // Verify no short-header tag grew to >= 63 bytes when neighboring cross-tag code exists
    for (i, slot) in slots.iter().enumerate() {
        let (s, pre, orig_end, is_code) = slot_spans[i];
        let orig_body_len = orig_end - (s + pre) + if slot.code == tag_code::DO_INIT_ACTION { 2 } else { 0 };
        let ps = offset_map(s) + pre;
        let pe = if i + 1 < slot_spans.len() {
            offset_map(slot_spans[i + 1].0)
        } else {
            new_buf.len()
        };
        if pe < ps {
            return (false, total_hooks);
        }
        let new_body_len =
            (pe - ps) + if slot.code == tag_code::DO_INIT_ACTION { 2 } else { 0 };
        if is_code
            && slot.header_encoding == HeaderEncoding::Short
            && orig_body_len < 63
            && new_body_len >= 63
        {
            return (false, total_hooks);
        }
    }

    for (i, slot) in slots.iter_mut().enumerate() {
        let (s, pre, _, is_code) = slot_spans[i];
        if !is_code {
            continue;
        }
        let ps = offset_map(s) + pre;
        let pe = if i + 1 < slot_spans.len() {
            offset_map(slot_spans[i + 1].0)
        } else {
            new_buf.len()
        };
        let slice = &new_buf[ps..pe];
        match slot.code {
            tag_code::DO_ACTION => {
                slot.set_parsed(TypedTag::DoAction(PayloadSlice::from_owned(slice.to_vec())));
            }
            tag_code::DO_INIT_ACTION => {
                let sprite_id = match &slot.payload {
                    TagPayload::Parsed(typed) => match &**typed {
                        TypedTag::DoInitAction(d) => d.sprite_id,
                        _ => CharacterId::STAGE,
                    },
                    _ => CharacterId::STAGE,
                };
                slot.set_parsed(TypedTag::DoInitAction(DoInitActionTag {
                    sprite_id,
                    actions: PayloadSlice::from_owned(slice.to_vec()),
                }));
            }
            other => {
                slot.set_opaque_bytes(other, slice.to_vec());
            }
        }
    }

    total_hooks += local_hooks;
    (all_ok, total_hooks)
}

fn is_valid_avm1_opcode(op: u8) -> bool {
    matches!(
        op,
        0x00 | 0x04..=0x15 | 0x17..=0x18 | 0x1C..=0x1D | 0x20..=0x2D | 0x30..=0x37
            | 0x3A..=0x55 | 0x60..=0x69 | 0x81 | 0x83 | 0x87..=0x88 | 0x8A..=0x8F
            | 0x94 | 0x96 | 0x99..=0x9B | 0x9D..=0x9F
    )
}

#[inline]
fn u16le_at(d: &[u8], p: usize) -> u16 {
    u16::from_le_bytes([d[p], d[p + 1]])
}

#[inline]
fn i16le_at(d: &[u8], p: usize) -> i16 {
    i16::from_le_bytes([d[p], d[p + 1]])
}

fn cstr_end(d: &[u8], mut p: usize, end: usize) -> usize {
    while p < end && d[p] != 0 {
        p += 1;
    }
    p
}

/// Renames `_level1`, `_level2`, ... (alone or before `.` / `/` / `:`) in place to `__famL1` (identical byte length!).
fn rename_level_in_place(d: &mut [u8], p: usize, end: usize) -> bool {
    if p + 7 > end || &d[p..p + 6] != b"_level" {
        return false;
    }
    if !d[p + 6].is_ascii_digit() || d[p + 6] == b'0' {
        return false;
    }
    let mut q = p + 7;
    while q < end && d[q].is_ascii_digit() {
        q += 1;
    }
    if q < end && !matches!(d[q], 0 | b'.' | b'/' | b':') {
        return false;
    }
    d[p + 1..p + 6].copy_from_slice(b"_famL");
    true
}

fn build_fam_load_call_seq(flags: u8, url_and_target: Option<&[u8]>) -> Vec<u8> {
    let mut o = Vec::with_capacity(48);
    if let Some(ut) = url_and_target {
        o.push(0x96); // Push
        let len = (ut.len() + 2) as u16;
        o.extend_from_slice(&len.to_le_bytes());
        let cut = (cstr_end(ut, 0, ut.len()) + 1).min(ut.len());
        o.push(0);
        o.extend_from_slice(&ut[..cut]);
        o.push(0);
        o.extend_from_slice(&ut[cut..]);
    }
    // Push "this"; GetVariable
    o.extend_from_slice(&[0x96, 6, 0, 0, b't', b'h', b'i', b's', 0, 0x1C]);
    // Push flags (int32), 4 (int32 arg count), "__famLoad"; CallFunction; Pop
    let name = b"__famLoad";
    o.push(0x96);
    let push_len = (5 + 5 + 1 + name.len() + 1) as u16;
    o.extend_from_slice(&push_len.to_le_bytes());
    o.push(7);
    o.extend_from_slice(&i32::from(flags).to_le_bytes());
    o.push(7);
    o.extend_from_slice(&4i32.to_le_bytes());
    o.push(0);
    o.extend_from_slice(name);
    o.push(0);
    o.push(0x3D); // CallFunction
    o.push(0x17); // Pop
    o
}

fn eval_single_pushed_bool(d: &[u8], p: usize, end: usize, version: u8) -> Option<bool> {
    if p >= end {
        return None;
    }
    let ty = d[p];
    let mut q = p + 1;
    let val = match ty {
        0 => {
            let e = cstr_end(d, q, end);
            let s = String::from_utf8_lossy(&d[q..e]);
            let b = if version >= 7 {
                !s.is_empty()
            } else {
                s.trim().parse::<f64>().map(|v| v != 0.0).unwrap_or(false)
            };
            q = (e + 1).min(end + 1);
            b
        }
        2 | 3 => false,
        5 => {
            if q >= end {
                return None;
            }
            let b = d[q] != 0;
            q += 1;
            b
        }
        7 => {
            if q + 4 > end {
                return None;
            }
            let b = (d[q] | d[q + 1] | d[q + 2] | d[q + 3]) != 0;
            q += 4;
            b
        }
        _ => return None,
    };
    (q == end).then_some(val)
}

fn rewrite_avm1_region(
    src: &[u8],
    entries: &[usize],
    fixed: &[(usize, usize)],
    editable: &dyn Fn(usize) -> bool,
    sites: &mut usize,
    version: u8,
) -> Option<(Vec<u8>, Box<dyn Fn(usize) -> usize>)> {
    let mut d = src.to_vec();
    let mut seen: BTreeMap<usize, (usize, i16)> = BTreeMap::new(); // offset -> (len, opcode or -2)
    for &(f_off, f_len) in fixed {
        if f_len > 0 {
            seen.insert(f_off, (f_len, -2));
        }
    }

    let mut todo: VecDeque<usize> = entries.iter().copied().collect();
    while let Some(mut p) = todo.pop_front() {
        let mut path: Vec<usize> = Vec::new();
        let mut discovered: Vec<usize> = Vec::new();
        let mut constant: Option<bool> = None;
        let mut junk = false;

        while p < d.len() && !seen.contains_key(&p) {
            let code = d[p];
            let mut len = 1usize;
            if code >= 0x80 {
                if p + 3 > d.len() {
                    junk = true;
                    break;
                }
                len = 3 + usize::from(u16le_at(&d, p + 1));
                if p + len > d.len() {
                    junk = true;
                    break;
                }
            }
            let overlaps_before = seen
                .range(..=p)
                .next_back()
                .is_some_and(|(&bo, &(bl, _))| bo + bl > p);
            let overlaps_after = seen.range(p..).next().is_some_and(|(&ao, _)| ao < p + len);
            if !is_valid_avm1_opcode(code) || overlaps_before || overlaps_after {
                junk = true;
                break;
            }
            seen.insert(p, (len, i16::from(code)));
            path.push(p);
            let end = p + len;
            if code == 0x00 {
                break;
            }
            if (code == 0x99 || code == 0x9D) && len == 5 {
                let rel = isize::from(i16le_at(&d, p + 3));
                let tgt = (end as isize) + rel;
                if tgt >= 0 && (tgt as usize) <= d.len() {
                    if code == 0x99 || constant == Some(true) {
                        discovered.push(tgt as usize);
                        break;
                    }
                    if constant.is_none() {
                        discovered.push(tgt as usize);
                    }
                }
            } else if (code == 0x9B || code == 0x8E) && len >= 5 {
                discovered.push(end + usize::from(u16le_at(&d, end - 2)));
            } else if code == 0x94 && len >= 5 {
                discovered.push(end + usize::from(u16le_at(&d, p + 3)));
            } else if code == 0x8F && len >= 10 {
                let a = end + usize::from(u16le_at(&d, p + 4));
                let b = a + usize::from(u16le_at(&d, p + 6));
                let c = b + usize::from(u16le_at(&d, p + 8));
                discovered.push(a);
                discovered.push(b);
                discovered.push(c);
            }

            constant = if code == 0x96 {
                eval_single_pushed_bool(&d, p + 3, end, version)
            } else if code == 0x12 {
                constant.map(|b| !b)
            } else {
                None
            };
            p = end;
        }

        if junk {
            for q in path {
                seen.remove(&q);
            }
        } else {
            for t in discovered {
                if t < d.len() {
                    todo.push_back(t);
                }
            }
        }
    }

    let mut recs: Vec<(usize, usize, i16)> = Vec::new();
    let mut cursor = 0usize;
    for (&off, &(len, code)) in &seen {
        if off > cursor {
            recs.push((cursor, off - cursor, -1));
        }
        recs.push((off, len, code));
        cursor = off + len;
    }
    if cursor < d.len() {
        recs.push((cursor, d.len() - cursor, -1));
    }

    let parsed_end = d.len();
    let mut renamed = false;
    let mut repl: Vec<Option<Vec<u8>>> = vec![None; recs.len()];
    let mut repl_actions: Vec<usize> = vec![0; recs.len()];
    let mut found = 0usize;

    for (i, &(off, len, code)) in recs.iter().enumerate() {
        let end = off + len;
        if code < 0 || !editable(off) {
            continue;
        }
        match code as u8 {
            0x88 if len >= 5 => {
                let mut q = off + 5;
                while q < end {
                    renamed |= rename_level_in_place(&mut d, q, end);
                    q = cstr_end(&d, q, end) + 1;
                }
            }
            0x96 => {
                let mut q = off + 3;
                while q < end {
                    let ty = d[q];
                    q += 1;
                    match ty {
                        0 => {
                            renamed |= rename_level_in_place(&mut d, q, end);
                            q = cstr_end(&d, q, end) + 1;
                        }
                        1 | 7 => q += 4,
                        6 => q += 8,
                        4 | 5 | 8 => q += 1,
                        9 => q += 2,
                        2 | 3 => {}
                        _ => break,
                    }
                }
            }
            0x8B if len >= 4 => {
                // ActionSetTarget: handle both "_level1..." and slash-syntax "/_level1..."
                let str_start = if off + 3 < end && d[off + 3] == b'/' {
                    off + 4
                } else {
                    off + 3
                };
                renamed |= rename_level_in_place(&mut d, str_start, end);
            }
            0x9A if len == 4 => {
                let f = d[off + 3];
                let mapped_flags = (f & 0x03)
                    | if (f & 0x40) != 0 { 0x04 } else { 0 }
                    | if (f & 0x80) != 0 { 0x08 } else { 0 };
                repl[i] = Some(build_fam_load_call_seq(mapped_flags, None));
                repl_actions[i] = 5;
                found += 1;
            }
            0x83 => {
                let t = cstr_end(&d, off + 3, end) + 1;
                let te = cstr_end(&d, t, end);
                if te < end && is_level_target(&d[t..te]) {
                    repl[i] = Some(build_fam_load_call_seq(0, Some(&src[off + 3..te + 1])));
                    repl_actions[i] = 6;
                    found += 1;
                }
            }
            _ => {}
        }
    }

    if found == 0 {
        return renamed.then(|| (d, Box::new(|q: usize| q) as Box<dyn Fn(usize) -> usize>));
    }

    let mut new_off = vec![0usize; recs.len() + 1];
    let mut cur_new = 0usize;
    for i in 0..recs.len() {
        new_off[i] = cur_new;
        cur_new += repl[i].as_ref().map_or(recs[i].1, Vec::len);
    }
    new_off[recs.len()] = cur_new;

    let recs_for_map: Arc<[(usize, bool)]> = recs
        .iter()
        .enumerate()
        .map(|(i, &(off, _, _))| (off, repl[i].is_some()))
        .collect::<Vec<_>>()
        .into();
    let new_off_arc: Arc<[usize]> = new_off.clone().into();
    let map_offset = move |old: usize| -> usize {
        if old >= parsed_end {
            return (old - parsed_end) + new_off_arc[recs_for_map.len()];
        }
        let idx = match recs_for_map.binary_search_by(|&(o, _)| o.cmp(&old)) {
            Ok(i) => i,
            Err(0) => 0,
            Err(i) => i - 1,
        };
        let (rec_off, is_replaced) = recs_for_map[idx];
        new_off_arc[idx] + if is_replaced { 0 } else { old - rec_off }
    };

    let mut out = Vec::with_capacity(cur_new);
    for (i, &(off, len, code)) in recs.iter().enumerate() {
        let end = off + len;
        let new_end = new_off[i + 1];
        if let Some(ref rep_bytes) = repl[i] {
            out.extend_from_slice(rep_bytes);
            continue;
        }
        let mut rec = d[off..end].to_vec();
        if code < 0 || !editable(off) {
            out.extend_from_slice(&rec);
            continue;
        }

        match code as u8 {
            0x99 | 0x9D if len == 5 => {
                let rel = isize::from(i16le_at(&rec, 3));
                let target_old = (end as isize) + rel;
                if target_old < 0 {
                    return renamed
                        .then(|| (d, Box::new(|q: usize| q) as Box<dyn Fn(usize) -> usize>));
                }
                let v = (map_offset(target_old as usize) as isize) - (new_end as isize);
                let Ok(v16) = i16::try_from(v) else {
                    return renamed
                        .then(|| (d, Box::new(|q: usize| q) as Box<dyn Fn(usize) -> usize>));
                };
                rec[3..5].copy_from_slice(&v16.to_le_bytes());
            }
            0x9B | 0x8E | 0x94 if len >= 5 => {
                let at = if code == 0x94 { 3 } else { len - 2 };
                let target_old = end + usize::from(u16le_at(&rec, at));
                let mapped = map_offset(target_old);
                if mapped < new_end || mapped - new_end > 65_535 {
                    return renamed
                        .then(|| (d, Box::new(|q: usize| q) as Box<dyn Fn(usize) -> usize>));
                }
                rec[at..at + 2].copy_from_slice(&((mapped - new_end) as u16).to_le_bytes());
            }
            0x8F if len >= 10 => {
                let a = end + usize::from(u16le_at(&rec, 4));
                let b = a + usize::from(u16le_at(&rec, 6));
                let c = b + usize::from(u16le_at(&rec, 8));
                let (na, nb, nc) = (map_offset(a), map_offset(b), map_offset(c));
                if na < new_end
                    || nb < na
                    || nc < nb
                    || na - new_end > 65_535
                    || nb - na > 65_535
                    || nc - nb > 65_535
                {
                    return renamed
                        .then(|| (d, Box::new(|q: usize| q) as Box<dyn Fn(usize) -> usize>));
                }
                rec[4..6].copy_from_slice(&((na - new_end) as u16).to_le_bytes());
                rec[6..8].copy_from_slice(&((nb - na) as u16).to_le_bytes());
                rec[8..10].copy_from_slice(&((nc - nb) as u16).to_le_bytes());
            }
            0x8A if len == 6 => {
                if !adjust_wait_for_frame_skip(&mut rec, 5, i, &recs, &repl, &repl_actions) {
                    return renamed
                        .then(|| (d, Box::new(|q: usize| q) as Box<dyn Fn(usize) -> usize>));
                }
            }
            0x8D if len == 4 => {
                if !adjust_wait_for_frame_skip(&mut rec, 3, i, &recs, &repl, &repl_actions) {
                    return renamed
                        .then(|| (d, Box::new(|q: usize| q) as Box<dyn Fn(usize) -> usize>));
                }
            }
            _ => {}
        }
        out.extend_from_slice(&rec);
    }

    *sites += found;
    Some((out, Box::new(map_offset)))
}

fn adjust_wait_for_frame_skip(
    rec: &mut [u8],
    at: usize,
    idx: usize,
    recs: &[(usize, usize, i16)],
    repl: &[Option<Vec<u8>>],
    repl_actions: &[usize],
) -> bool {
    let skip = usize::from(rec[at]);
    let mut left = skip;
    let mut extra = 0usize;
    let mut k = idx + 1;
    while left > 0 && k < recs.len() {
        if recs[k].2 < 0 {
            k += 1;
            continue;
        }
        left -= 1;
        if repl[k].is_some() {
            extra += repl_actions[k].saturating_sub(1);
        }
        k += 1;
    }
    if skip + extra > 255 {
        return false;
    }
    rec[at] = (skip + extra) as u8;
    true
}

fn is_level_target(bytes: &[u8]) -> bool {
    bytes.len() >= 7
        && &bytes[..6] == b"_level"
        && bytes[6..].iter().all(|b| b.is_ascii_digit())
}
