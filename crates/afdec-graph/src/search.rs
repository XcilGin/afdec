//! Unified Zero-Cap Multi-Scope Workspace Search Engine (`graph.search`).
//!
//! Covers all 6 canonical scopes (`Code`, `Symbol`, `Text`, `Constant`, `FrameLabel`, `Asset`)
//! across both AVM1 and AVM2, root Stage and arbitrarily nested `DefineSprite` timelines, legacy
//! local-codepage strings/glyphs, HTML-stripped `DefineEditText`, zlib-inflated `DefineBinaryData`,
//! and workspace sidecars, producing exact 1-based `(line, column)` anchors and calibrated
//! signal-to-noise relevance scores (`code declarations > callsites/bodies > symbols > constants/text/labels > static assets`).

use crate::error::GraphError;
use crate::movie::MovieSnapshot;
use crate::symbol::{build_edit_text_summary, build_static_text_summary, SymbolKind};
use crate::workspace::WorkspaceGraph;
use crate::xref::collect_entry_reachable_pcs;
use afdec_avm1::action::{Action, PushValue};
use afdec_avm1::decompile_cluster_entry_with_codepage;
use afdec_avm2::lift::{extract_qname_parts, inspect_class_outline_fast, Avm2OutlineMember};
use afdec_avm2::op::{decode_instructions, Avm2Op};
use afdec_avm2::pool::{ConstantKind, MultinameInfo};
use afdec_avm2::{decompile_class, decompile_script, list_classes, AbcFileSnapshot, TraitData};
use afdec_core::{
    centered_utf8_snippet, AfdecUri, AssetUriKind, CharacterId, EntityTarget, MatchSpan, MovieId,
    TextMatcher,
};
use afdec_swf::{decompress_zlib_payload, TagPayload, TypedTag};
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::cmp::Reverse;

/// Canonical 6-domain search scope for [`search_workspace`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum GraphSearchScope {
    Code,
    Symbol,
    Text,
    Constant,
    FrameLabel,
    Asset,
}

impl GraphSearchScope {
    pub const ALL: [Self; 6] = [
        Self::Code,
        Self::Symbol,
        Self::Text,
        Self::Constant,
        Self::FrameLabel,
        Self::Asset,
    ];
}

/// Options controlling [`search_workspace`].
#[derive(Debug, Clone)]
pub struct GraphSearchOptions {
    pub query: String,
    pub regex: bool,
    pub case_insensitive: bool,
    /// Empty or `None` searches all 6 scopes.
    pub scopes: Option<Vec<GraphSearchScope>>,
    pub movie_filter: Option<String>,
}

/// Single high-SNR search hit with exact 1-based `(line, column)` location anchors.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct GraphSearchHit {
    pub uri: AfdecUri,
    pub scope: GraphSearchScope,
    pub kind: String,
    pub snippet: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub line: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub column: Option<u32>,
    pub score: u32,
}

/// Complete un-truncated ranked search output across the workspace (caller applies deterministic cursor pagination).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct GraphSearchOutput {
    pub hits: Vec<GraphSearchHit>,
}

/// Executes a full-surface, zero-artificial-cap search across `ws` with calibrated relevance scoring.
pub fn search_workspace(
    ws: &WorkspaceGraph,
    opts: &GraphSearchOptions,
) -> Result<GraphSearchOutput, GraphError> {
    if opts.query.is_empty() {
        return Ok(GraphSearchOutput { hits: Vec::new() });
    }
    let matcher =
        TextMatcher::new(&opts.query, opts.regex).map_err(GraphError::InvalidOperation)?;

    let active_scopes: FxHashSet<GraphSearchScope> = match &opts.scopes {
        Some(list) if !list.is_empty() => list.iter().copied().collect(),
        _ => GraphSearchScope::ALL.into_iter().collect(),
    };

    let target_movies: Vec<(usize, MovieId)> = match opts.movie_filter.as_deref() {
        Some(alias) => {
            let mid = ws.movie_id_by_alias(alias)?;
            vec![(0, mid)]
        }
        None => ws.movie_order.iter().copied().enumerate().collect(),
    };

    let mut ranked: Vec<(usize, GraphSearchHit)> = Vec::new();

    for &(order_idx, mid) in &target_movies {
        let Some(movie) = ws.movies.get(&mid) else {
            continue;
        };
        if active_scopes.contains(&GraphSearchScope::Code) {
            let mut h = search_movie_code(movie, &matcher);
            ranked.extend(h.drain(..).map(|hit| (order_idx, hit)));
        }
        if active_scopes.contains(&GraphSearchScope::Symbol) {
            let mut h = search_movie_symbols(movie, &matcher);
            ranked.extend(h.drain(..).map(|hit| (order_idx, hit)));
        }
        if active_scopes.contains(&GraphSearchScope::Text) {
            let mut h = search_movie_texts(movie, &matcher);
            ranked.extend(h.drain(..).map(|hit| (order_idx, hit)));
        }
        if active_scopes.contains(&GraphSearchScope::Constant) {
            let mut h = search_movie_constants(movie, &matcher);
            ranked.extend(h.drain(..).map(|hit| (order_idx, hit)));
        }
        if active_scopes.contains(&GraphSearchScope::FrameLabel) {
            let mut h = search_movie_frame_labels(movie, &matcher);
            ranked.extend(h.drain(..).map(|hit| (order_idx, hit)));
        }
        if active_scopes.contains(&GraphSearchScope::Asset) {
            let mut h = search_movie_assets(movie, &matcher);
            ranked.extend(h.drain(..).map(|hit| (order_idx, hit)));
        }
    }

    // Workspace sidecar files under `Asset` scope when no single-movie filter excludes workspace files.
    if active_scopes.contains(&GraphSearchScope::Asset) && opts.movie_filter.is_none() {
        if let Some(&first_mid) = ws.movie_order.first() {
            if let Some(first_movie) = ws.movies.get(&first_mid) {
                for sc in &ws.sidecar_files {
                    if let Some(span) = matcher.find_match(&sc.rel_path) {
                        let score = calibrate_name_score(&sc.rel_path, span, 560, 500, 430);
                        ranked.push((
                            0,
                            GraphSearchHit {
                                uri: AfdecUri::stage(&first_movie.alias),
                                scope: GraphSearchScope::Asset,
                                kind: "sidecar_file".to_owned(),
                                snippet: format!("sidecar {} ({} B)", sc.rel_path, sc.size_bytes),
                                line: None,
                                column: Some(char_col_at(&sc.rel_path, span.byte_start)),
                                score,
                            },
                        ));
                    }
                }
            }
        }
    }

    // Deterministic global sort: highest relevance score first, then movie order, URI, line, column, kind.
    ranked.sort_by(|(ord_a, a), (ord_b, b)| {
        Reverse(a.score)
            .cmp(&Reverse(b.score))
            .then_with(|| ord_a.cmp(ord_b))
            .then_with(|| a.uri.to_string().cmp(&b.uri.to_string()))
            .then_with(|| a.line.unwrap_or(0).cmp(&b.line.unwrap_or(0)))
            .then_with(|| a.column.unwrap_or(0).cmp(&b.column.unwrap_or(0)))
            .then_with(|| a.kind.cmp(&b.kind))
    });

    // Deduplicate identical `(uri, kind, line)` entries keeping the highest-scored hit.
    let mut seen: FxHashSet<(AfdecUri, String, Option<u32>, String)> = FxHashSet::default();
    let mut hits = Vec::with_capacity(ranked.len());
    for (_, hit) in ranked {
        let dedup_snip = if hit.line.is_some() {
            String::new()
        } else {
            hit.snippet.clone()
        };
        if seen.insert((hit.uri.clone(), hit.kind.clone(), hit.line, dedup_snip)) {
            hits.push(hit);
        }
    }

    Ok(GraphSearchOutput { hits })
}

// ============================================================================
// 1. Code Scope (Parallel Full-Unit Decompilation + Exact Line/Column Anchors)
// ============================================================================

fn search_movie_code(movie: &MovieSnapshot, matcher: &TextMatcher) -> Vec<GraphSearchHit> {
    let mut out = Vec::new();

    let mut class_jobs: Vec<(usize, usize)> = Vec::new();
    let mut script_jobs: Vec<(usize, usize)> = Vec::new();
    for (abc_idx, abc) in movie.abcs.iter().enumerate() {
        let cls_count = abc.instances.len().min(abc.classes.len());
        for cidx in 0..cls_count {
            class_jobs.push((abc_idx, cidx));
        }
        for (sidx, script) in abc.scripts.iter().enumerate() {
            let has_non_class = script
                .traits
                .iter()
                .any(|t| !matches!(t.data, TraitData::Class { .. }));
            if has_non_class || (abc.scripts.len() == 1 && abc.instances.is_empty()) {
                script_jobs.push((abc_idx, sidx));
            }
        }
    }

    let as3_class_hits: Vec<Vec<GraphSearchHit>> = class_jobs
        .par_iter()
        .map(|&(abc_idx, cidx)| search_single_as3_class(movie, abc_idx, cidx, matcher))
        .collect();
    for mut batch in as3_class_hits {
        out.append(&mut batch);
    }

    let as3_script_hits: Vec<Vec<GraphSearchHit>> = script_jobs
        .par_iter()
        .map(|&(abc_idx, sidx)| search_single_as3_script(movie, abc_idx, sidx, matcher))
        .collect();
    for mut batch in as3_script_hits {
        out.append(&mut batch);
    }

    let as2_hits: Vec<Vec<GraphSearchHit>> = movie
        .as2_units
        .par_iter()
        .map(|unit_entry| search_single_as2_unit(movie, unit_entry, matcher))
        .collect();
    for mut batch in as2_hits {
        out.append(&mut batch);
    }

    out
}

fn search_single_as3_class(
    movie: &MovieSnapshot,
    abc_idx: usize,
    cidx: usize,
    matcher: &TextMatcher,
) -> Vec<GraphSearchHit> {
    let abc = &movie.abcs[abc_idx];
    let inst = &abc.instances[cidx];
    let (ns_uri, cname, _) = extract_qname_parts(abc, inst.name);
    let qname = if ns_uri.is_empty() {
        cname.as_str().to_owned()
    } else {
        format!("{ns_uri}.{cname}")
    };
    let class_uri = AfdecUri::as3(&movie.alias, &qname, None);
    let mut hits = Vec::new();

    let Ok(dec) = decompile_class(abc, cidx) else {
        if let Some(span) = matcher.find_match(&qname) {
            hits.push(GraphSearchHit {
                uri: class_uri,
                scope: GraphSearchScope::Code,
                kind: "as3_class".to_owned(),
                snippet: format!("class {qname}"),
                line: Some(1),
                column: Some(char_col_at(&qname, span.byte_start)),
                score: calibrate_name_score(&qname, span, 1000, 910, 830),
            });
        }
        return hits;
    };

    let source = &dec.source;
    let lines: Vec<&str> = source.lines().collect();
    let outline_members = inspect_class_outline_fast(abc, cidx)
        .map(|o| o.members)
        .unwrap_or_default();
    let member_spans = index_as3_printed_member_lines(source, cname.as_str(), &outline_members);

    // High-priority class declaration match
    if let Some(span) = matcher.find_match(&qname) {
        let cls_line = find_class_header_line(&lines, cname.as_str()).unwrap_or(1);
        let line_str = lines
            .get(cls_line.saturating_sub(1) as usize)
            .copied()
            .unwrap_or("");
        hits.push(GraphSearchHit {
            uri: class_uri.clone(),
            scope: GraphSearchScope::Code,
            kind: "as3_class".to_owned(),
            snippet: trimmed_snippet(line_str, 0, line_str.len()),
            line: Some(cls_line),
            column: Some(1),
            score: calibrate_name_score(&qname, span, 1000, 910, 830),
        });
    }

    // High-priority member declaration matches
    for ms in &member_spans {
        if let Some(span) = matcher.find_match(&ms.raw_name) {
            let member_uri = AfdecUri::as3(&movie.alias, &qname, Some(ms.anchor.clone()));
            let line_str = lines
                .get(ms.start_line.saturating_sub(1) as usize)
                .copied()
                .unwrap_or("");
            hits.push(GraphSearchHit {
                uri: member_uri,
                scope: GraphSearchScope::Code,
                kind: ms.decl_kind.clone(),
                snippet: trimmed_snippet(line_str, 0, line_str.len()),
                line: Some(ms.start_line),
                column: Some(1),
                score: calibrate_name_score(&ms.raw_name, span, 960, 880, 810),
            });
        }
    }

    // Full decompiled source matches (1 hit per matching line, attributed to exact member URI!)
    for (idx_0, &line_text) in lines.iter().enumerate() {
        let Some(mspan) = matcher.find_match(line_text) else {
            continue;
        };
        let line_1 = (idx_0 as u32) + 1;
        let col_1 = char_col_at(line_text, mspan.byte_start);
        let owner_member = member_spans
            .iter()
            .find(|ms| line_1 >= ms.start_line && line_1 <= ms.end_line);
        let (target_uri, hit_kind) = match owner_member {
            Some(ms) => (
                AfdecUri::as3(&movie.alias, &qname, Some(ms.anchor.clone())),
                if line_1 == ms.start_line {
                    ms.decl_kind.as_str()
                } else {
                    "as3_code"
                },
            ),
            None => (class_uri.clone(), "as3_code"),
        };
        let score = if hit_kind != "as3_code" {
            860
        } else if is_word_bounded_match(line_text, mspan) {
            730
        } else {
            660
        };
        hits.push(GraphSearchHit {
            uri: target_uri,
            scope: GraphSearchScope::Code,
            kind: hit_kind.to_owned(),
            snippet: trimmed_snippet(line_text, mspan.byte_start, mspan.byte_end),
            line: Some(line_1),
            column: Some(col_1),
            score,
        });
    }

    hits
}

fn search_single_as3_script(
    movie: &MovieSnapshot,
    abc_idx: usize,
    sidx: usize,
    matcher: &TextMatcher,
) -> Vec<GraphSearchHit> {
    let abc = &movie.abcs[abc_idx];
    let Ok(dec) = decompile_script(abc, sidx) else {
        return Vec::new();
    };
    let pseudo_cls = format!("__script_{}_{}", abc.abc_id.0, sidx);
    let script_uri = AfdecUri::as3(&movie.alias, &pseudo_cls, None);

    let mut hits = Vec::new();
    for (idx_0, line_text) in dec.source.lines().enumerate() {
        let Some(mspan) = matcher.find_match(line_text) else {
            continue;
        };
        let line_1 = (idx_0 as u32) + 1;
        let col_1 = char_col_at(line_text, mspan.byte_start);
        let is_decl = line_text.contains("function ") || line_text.contains("const ");
        let score = if is_decl {
            890
        } else if is_word_bounded_match(line_text, mspan) {
            720
        } else {
            650
        };
        hits.push(GraphSearchHit {
            uri: script_uri.clone(),
            scope: GraphSearchScope::Code,
            kind: if is_decl {
                "as3_script_decl".to_owned()
            } else {
                "as3_script".to_owned()
            },
            snippet: trimmed_snippet(line_text, mspan.byte_start, mspan.byte_end),
            line: Some(line_1),
            column: Some(col_1),
            score,
        });
    }
    hits
}

fn search_single_as2_unit(
    movie: &MovieSnapshot,
    unit_entry: &crate::movie::As2UnitEntry,
    matcher: &TextMatcher,
) -> Vec<GraphSearchHit> {
    let mut hits = Vec::new();
    let afdec_uri: AfdecUri = unit_entry.uri.clone().into();
    let uri_str = unit_entry.uri.to_string();
    if let Some(span) = matcher.find_match(&uri_str) {
        hits.push(GraphSearchHit {
            uri: afdec_uri.clone(),
            scope: GraphSearchScope::Code,
            kind: "as2_unit".to_owned(),
            snippet: uri_str.clone(),
            line: Some(1),
            column: Some(char_col_at(&uri_str, span.byte_start)),
            score: 760,
        });
    }

    let Some(cluster) = movie.avm1_clusters.get(unit_entry.cluster_idx) else {
        return hits;
    };
    let Some(entry) = cluster.entries.get(unit_entry.entry_idx) else {
        return hits;
    };
    let dec = decompile_cluster_entry_with_codepage(cluster, entry, movie.legacy_codepage);

    for (idx_0, line_text) in dec.source.lines().enumerate() {
        let Some(mspan) = matcher.find_match(line_text) else {
            continue;
        };
        let line_1 = (idx_0 as u32) + 1;
        let col_1 = char_col_at(line_text, mspan.byte_start);
        let trimmed = line_text.trim_start();
        let is_fn_decl = trimmed.starts_with("function ")
            || trimmed.contains(".prototype.")
            || trimmed.starts_with("class ");
        let score = if is_fn_decl {
            920
        } else if is_word_bounded_match(line_text, mspan) {
            730
        } else {
            660
        };
        hits.push(GraphSearchHit {
            uri: afdec_uri.clone(),
            scope: GraphSearchScope::Code,
            kind: if is_fn_decl {
                "as2_function".to_owned()
            } else {
                "as2_code".to_owned()
            },
            snippet: trimmed_snippet(line_text, mspan.byte_start, mspan.byte_end),
            line: Some(line_1),
            column: Some(col_1),
            score,
        });
    }
    hits
}

/// 1-based line interval `[start_line, end_line]` of a printed AVM2 class member inside decompiled source.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrintedMemberSpan {
    pub raw_name: String,
    pub anchor: String,
    pub decl_kind: String,
    pub start_line: u32,
    pub end_line: u32,
}

/// Maps every declared member of an AVM2 class outline to its 1-based `[start_line, end_line]` span inside `source`.
pub fn index_as3_printed_member_lines(
    source: &str,
    class_short_name: &str,
    members: &[Avm2OutlineMember],
) -> Vec<PrintedMemberSpan> {
    let lines: Vec<&str> = source.lines().collect();
    let mut cursor_line = 0usize;
    let mut out = Vec::new();

    for m in members {
        let bare_name = m
            .name
            .strip_prefix("get:")
            .or_else(|| m.name.strip_prefix("set:"))
            .unwrap_or(&m.name);
        let base_anchor = match m.ns_anchor {
            Some(ns) => format!("{bare_name}@ns{ns}"),
            None => bare_name.to_owned(),
        };
        let (anchor, needle, decl_kind, is_block) = match m.kind {
            "constructor" => (
                "constructor".to_owned(),
                format!("function {class_short_name}("),
                "as3_constructor",
                true,
            ),
            "cinit" => {
                continue;
            }
            "getter" => (
                format!("get:{base_anchor}"),
                format!("function get {bare_name}("),
                "as3_getter",
                true,
            ),
            "setter" => (
                format!("set:{base_anchor}"),
                format!("function set {bare_name}("),
                "as3_setter",
                true,
            ),
            "method" => (
                base_anchor,
                format!("function {bare_name}("),
                "as3_method",
                true,
            ),
            "const" => (base_anchor, format!("const {bare_name}"), "as3_const", false),
            _ => (base_anchor, format!("var {bare_name}"), "as3_field", false),
        };

        // Search forward from cursor_line first, falling back to full scan if printer reordered traits.
        let found_idx = lines
            .iter()
            .enumerate()
            .skip(cursor_line)
            .find(|(_, l)| l.contains(&needle))
            .or_else(|| lines.iter().enumerate().find(|(_, l)| l.contains(&needle)))
            .map(|(i, _)| i);

        let Some(start_0) = found_idx else {
            continue;
        };
        let end_0 = if is_block {
            find_matching_brace_end_line(&lines, start_0)
        } else {
            start_0
        };
        if end_0 >= cursor_line {
            cursor_line = end_0.saturating_add(1);
        }
        out.push(PrintedMemberSpan {
            raw_name: bare_name.to_owned(),
            anchor,
            decl_kind: decl_kind.to_owned(),
            start_line: (start_0 as u32) + 1,
            end_line: (end_0 as u32) + 1,
        });
    }

    out
}

fn find_class_header_line(lines: &[&str], short_name: &str) -> Option<u32> {
    let class_pat = format!("class {short_name}");
    let iface_pat = format!("interface {short_name}");
    for (i, line) in lines.iter().enumerate() {
        if line.contains(&class_pat) || line.contains(&iface_pat) {
            return Some((i as u32) + 1);
        }
    }
    None
}

fn find_matching_brace_end_line(lines: &[&str], start_0: usize) -> usize {
    let mut depth = 0i32;
    let mut saw_open = false;
    for (idx, &line) in lines.iter().enumerate().skip(start_0) {
        let mut in_str: Option<u8> = None;
        let bytes = line.as_bytes();
        let mut j = 0usize;
        while j < bytes.len() {
            let b = bytes[j];
            if let Some(q) = in_str {
                if b == b'\\' {
                    j += 2;
                    continue;
                }
                if b == q {
                    in_str = None;
                }
            } else if b == b'/' && j + 1 < bytes.len() && bytes[j + 1] == b'/' {
                break;
            } else if b == b'"' || b == b'\'' {
                in_str = Some(b);
            } else if b == b'{' {
                depth += 1;
                saw_open = true;
            } else if b == b'}' {
                depth -= 1;
                if saw_open && depth <= 0 {
                    return idx;
                }
            }
            j += 1;
        }
        if !saw_open && line.trim_end().ends_with(';') {
            return idx;
        }
    }
    start_0
}

// ============================================================================
// 2. Symbol Scope (Stage + All Defined/Imported Symbols + DisplayList Instances)
// ============================================================================

fn search_movie_symbols(movie: &MovieSnapshot, matcher: &TextMatcher) -> Vec<GraphSearchHit> {
    let mut hits = Vec::new();

    // Stage
    let stage_uri = AfdecUri::stage(&movie.alias);
    let stage_str = stage_uri.to_string();
    if let Some(span) = matcher.find_match(&stage_str) {
        hits.push(GraphSearchHit {
            uri: stage_uri.clone(),
            scope: GraphSearchScope::Symbol,
            kind: "stage".to_owned(),
            snippet: format!("Stage ({} frames)", movie.container.header.frame_count),
            line: Some(1),
            column: Some(char_col_at(&stage_str, span.byte_start)),
            score: 600,
        });
    }

    // All defined & imported symbols (sorted by CharacterId)
    let mut cids: Vec<CharacterId> = movie.symbols.keys().copied().collect();
    cids.sort_unstable();
    for cid in cids {
        let entry = movie.symbols[&cid];
        let sym_uri = AfdecUri::symbol_id(&movie.alias, cid);
        let kind_label = format_symbol_kind(entry.kind);
        let label_probe = format!("{} {} CharacterId({})", sym_uri, kind_label, cid.0);
        if let Some(span) = matcher.find_match(&label_probe) {
            hits.push(GraphSearchHit {
                uri: sym_uri,
                scope: GraphSearchScope::Symbol,
                kind: kind_label.to_owned(),
                snippet: format!("{kind_label} CharacterId({})", cid.0),
                line: None,
                column: None,
                score: calibrate_name_score(&label_probe, span, 720, 620, 520),
            });
        }
    }

    // SymbolClass bindings (all multi-class bindings per CharacterId, including Stage document class!)
    let mut bound_cids: Vec<CharacterId> = movie
        .as3_all_symbol_bindings
        .keys()
        .chain(movie.as3_symbol_bindings.keys())
        .copied()
        .collect();
    bound_cids.sort_unstable();
    bound_cids.dedup();
    for cid in bound_cids {
        let sym_uri = symbol_or_stage_uri(&movie.alias, cid);
        let mut classes: Vec<&str> = Vec::new();
        if let Some(list) = movie.as3_all_symbol_bindings.get(&cid) {
            for c in list {
                classes.push(c.as_str());
            }
        }
        if let Some(c) = movie.as3_symbol_bindings.get(&cid) {
            if !classes.contains(&c.as_str()) {
                classes.push(c.as_str());
            }
        }
        for cls in classes {
            if let Some(span) = matcher.find_match(cls) {
                hits.push(GraphSearchHit {
                    uri: sym_uri.clone(),
                    scope: GraphSearchScope::Symbol,
                    kind: "symbol_class".to_owned(),
                    snippet: format!("SymbolClass `{cls}` -> CharacterId({})", cid.0),
                    line: None,
                    column: Some(char_col_at(cls, span.byte_start)),
                    score: calibrate_name_score(cls, span, 800, 710, 610),
                });
            }
        }
    }

    // ExportAssets linkages
    let mut exp_cids: Vec<CharacterId> = movie.as2_exports.keys().copied().collect();
    exp_cids.sort_unstable();
    for cid in exp_cids {
        let sym_uri = symbol_or_stage_uri(&movie.alias, cid);
        for exp in &movie.as2_exports[&cid] {
            if let Some(span) = matcher.find_match(exp) {
                hits.push(GraphSearchHit {
                    uri: sym_uri.clone(),
                    scope: GraphSearchScope::Symbol,
                    kind: "export_asset".to_owned(),
                    snippet: format!("ExportAssets `{exp}` -> CharacterId({})", cid.0),
                    line: None,
                    column: Some(char_col_at(exp, span.byte_start)),
                    score: calibrate_name_score(exp, span, 800, 710, 610),
                });
            }
        }
    }

    // ImportAssets linkages
    let mut imp_cids: Vec<CharacterId> = movie.imports.keys().copied().collect();
    imp_cids.sort_unstable();
    for cid in imp_cids {
        let (ref url, ref exp_name) = movie.imports[&cid];
        let combined = format!("{exp_name} ({url})");
        if let Some(span) = matcher.find_match(&combined) {
            hits.push(GraphSearchHit {
                uri: AfdecUri::symbol_id(&movie.alias, cid),
                scope: GraphSearchScope::Symbol,
                kind: "import_asset".to_owned(),
                snippet: format!(
                    "ImportAssets `{exp_name}` from `{url}` -> CharacterId({})",
                    cid.0
                ),
                line: None,
                column: Some(char_col_at(&combined, span.byte_start)),
                score: calibrate_name_score(&combined, span, 770, 680, 580),
            });
        }
    }

    // DisplayList instance names, mid-timeline name_overrides, and PlaceObject3/4 class_names
    // across Stage AND every DefineSprite timeline!
    let mut tl_owners: Vec<CharacterId> = movie.timelines.keys().copied().collect();
    tl_owners.sort_unstable();
    for owner in tl_owners {
        let tl = &movie.timelines[&owner];
        let owner_uri = symbol_or_stage_uri(&movie.alias, owner);
        for tr in &tl.tracks {
            let target_uri =
                if !tr.character_id.is_stage() && movie.symbols.contains_key(&tr.character_id) {
                    AfdecUri::symbol_id(&movie.alias, tr.character_id)
                } else {
                    owner_uri.clone()
                };
            if let Some(ref iname) = tr.instance_name {
                if let Some(span) = matcher.find_match(iname) {
                    hits.push(GraphSearchHit {
                        uri: target_uri.clone(),
                        scope: GraphSearchScope::Symbol,
                        kind: "instance_name".to_owned(),
                        snippet: format!(
                            "instance `{iname}` in {owner_uri} depth={} frames={}..={}",
                            tr.depth, tr.start_frame, tr.end_frame
                        ),
                        line: Some(u32::from(tr.start_frame)),
                        column: Some(char_col_at(iname, span.byte_start)),
                        score: calibrate_name_score(iname, span, 780, 690, 590),
                    });
                }
            }
            if let Some(ref cname) = tr.class_name {
                if let Some(span) = matcher.find_match(cname) {
                    hits.push(GraphSearchHit {
                        uri: target_uri.clone(),
                        scope: GraphSearchScope::Symbol,
                        kind: "place_class_name".to_owned(),
                        snippet: format!(
                            "PlaceObject class `{cname}` in {owner_uri} depth={} frame={}",
                            tr.depth, tr.start_frame
                        ),
                        line: Some(u32::from(tr.start_frame)),
                        column: Some(char_col_at(cname, span.byte_start)),
                        score: calibrate_name_score(cname, span, 760, 670, 570),
                    });
                }
            }
            for kf in &tr.keyframes {
                if let Some(ref ov) = kf.name_override {
                    if let Some(span) = matcher.find_match(ov) {
                        hits.push(GraphSearchHit {
                            uri: target_uri.clone(),
                            scope: GraphSearchScope::Symbol,
                            kind: "instance_name_override".to_owned(),
                            snippet: format!(
                                "instance rename `{ov}` in {owner_uri} depth={} frame={}",
                                tr.depth, kf.frame
                            ),
                            line: Some(u32::from(kf.frame)),
                            column: Some(char_col_at(ov, span.byte_start)),
                            score: calibrate_name_score(ov, span, 770, 680, 580),
                        });
                    }
                }
            }
        }
    }

    hits
}

// ============================================================================
// 3. Text Scope (DefineEditText HTML/Plain/Variable + DefineText/2 Static Glyphs)
// ============================================================================

fn search_movie_texts(movie: &MovieSnapshot, matcher: &TextMatcher) -> Vec<GraphSearchHit> {
    let mut hits = Vec::new();
    let mut cids: Vec<CharacterId> = movie
        .symbols
        .iter()
        .filter_map(|(&cid, e)| {
            matches!(e.kind, SymbolKind::EditText | SymbolKind::StaticText).then_some(cid)
        })
        .collect();
    cids.sort_unstable();

    for cid in cids {
        let entry = movie.symbols[&cid];
        let Some(slot) = movie.container.tags.get(entry.tag_index) else {
            continue;
        };
        let TagPayload::Parsed(ref typed) = slot.payload else {
            continue;
        };
        let sym_uri = AfdecUri::symbol_id(&movie.alias, cid);
        match &**typed {
            TypedTag::DefineEditText(edit) => {
                let summary = build_edit_text_summary(movie, edit);
                if let Some(ref var_name) = summary.variable_name {
                    if let Some(span) = matcher.find_match(var_name) {
                        hits.push(GraphSearchHit {
                            uri: sym_uri.clone(),
                            scope: GraphSearchScope::Text,
                            kind: "edit_text_variable".to_owned(),
                            snippet: format!("variable `{var_name}` on EditText({})", cid.0),
                            line: Some(1),
                            column: Some(char_col_at(var_name, span.byte_start)),
                            score: calibrate_name_score(var_name, span, 700, 620, 530),
                        });
                    }
                }
                let mut matched_decoded = false;
                if let Some(ref decoded) = summary.decoded_text {
                    for (idx_0, line_text) in decoded.lines().enumerate() {
                        if let Some(span) = matcher.find_match(line_text) {
                            matched_decoded = true;
                            hits.push(GraphSearchHit {
                                uri: sym_uri.clone(),
                                scope: GraphSearchScope::Text,
                                kind: "edit_text".to_owned(),
                                snippet: trimmed_snippet(line_text, span.byte_start, span.byte_end),
                                line: Some((idx_0 as u32) + 1),
                                column: Some(char_col_at(line_text, span.byte_start)),
                                score: calibrate_name_score(line_text, span, 640, 560, 490),
                            });
                        }
                    }
                }
                if !matched_decoded && summary.html {
                    if let Some(ref raw_html) = summary.initial_text {
                        for (idx_0, line_text) in raw_html.lines().enumerate() {
                            if let Some(span) = matcher.find_match(line_text) {
                                hits.push(GraphSearchHit {
                                    uri: sym_uri.clone(),
                                    scope: GraphSearchScope::Text,
                                    kind: "edit_text_html".to_owned(),
                                    snippet: trimmed_snippet(
                                        line_text,
                                        span.byte_start,
                                        span.byte_end,
                                    ),
                                    line: Some((idx_0 as u32) + 1),
                                    column: Some(char_col_at(line_text, span.byte_start)),
                                    score: 460,
                                });
                            }
                        }
                    }
                }
            }
            TypedTag::DefineText(text) => {
                let summary = build_static_text_summary(movie, text);
                if let Some(ref decoded) = summary.decoded_text {
                    for (idx_0, line_text) in decoded.lines().enumerate() {
                        if let Some(span) = matcher.find_match(line_text) {
                            hits.push(GraphSearchHit {
                                uri: sym_uri.clone(),
                                scope: GraphSearchScope::Text,
                                kind: "static_text".to_owned(),
                                snippet: trimmed_snippet(line_text, span.byte_start, span.byte_end),
                                line: Some((idx_0 as u32) + 1),
                                column: Some(char_col_at(line_text, span.byte_start)),
                                score: calibrate_name_score(line_text, span, 620, 540, 480),
                            });
                        }
                    }
                }
            }
            _ => {}
        }
    }

    hits
}

// ============================================================================
// 4. Constant Scope (AVM2 CPool Attributed to Real Code URIs + AVM1 Pools/Pushes)
// ============================================================================

fn search_movie_constants(movie: &MovieSnapshot, matcher: &TextMatcher) -> Vec<GraphSearchHit> {
    let mut hits = Vec::new();

    for abc in &movie.abcs {
        let mut matching_str_indices: FxHashMap<u32, MatchSpan> = FxHashMap::default();
        for idx in 1..=abc.cpool.string_len() {
            if let Ok(Some(s)) = abc.cpool.get_string(idx) {
                if !s.is_empty() {
                    if let Some(span) = matcher.find_match(s.as_str()) {
                        matching_str_indices.insert(idx, span);
                    }
                }
            }
        }

        let mut matching_int_indices: Vec<(u32, String)> = Vec::new();
        for idx in 1..=abc.cpool.int_len() {
            if let Ok(v) = abc.cpool.get_int(idx) {
                let s = v.to_string();
                if matcher.find_match(&s).is_some() {
                    matching_int_indices.push((idx, s));
                }
            }
        }
        let mut matching_uint_indices: Vec<(u32, String)> = Vec::new();
        for idx in 1..=abc.cpool.uint_len() {
            if let Ok(v) = abc.cpool.get_uint(idx) {
                let s = v.to_string();
                if matcher.find_match(&s).is_some() {
                    matching_uint_indices.push((idx, s));
                }
            }
        }
        let mut matching_dbl_indices: Vec<(u32, String)> = Vec::new();
        for idx in 1..=abc.cpool.double_len() {
            if let Ok(v) = abc.cpool.get_double(idx) {
                if v.is_finite() {
                    let s = v.to_string();
                    if matcher.find_match(&s).is_some() {
                        matching_dbl_indices.push((idx, s));
                    }
                }
            }
        }

        if matching_str_indices.is_empty()
            && matching_int_indices.is_empty()
            && matching_uint_indices.is_empty()
            && matching_dbl_indices.is_empty()
        {
            continue;
        }

        let attr = build_abc_constant_attribution(&movie.alias, abc, &matching_str_indices);
        let fallback_uri = default_real_abc_uri(&movie.alias, abc);

        let mut sorted_sidx: Vec<u32> = matching_str_indices.keys().copied().collect();
        sorted_sidx.sort_unstable();
        for sidx in sorted_sidx {
            let span = matching_str_indices[&sidx];
            let Ok(Some(s)) = abc.cpool.get_string(sidx) else {
                continue;
            };
            let text = s.as_str();
            let col = char_col_at(text, span.byte_start);
            let uri = attr
                .string_owners
                .get(&sidx)
                .cloned()
                .unwrap_or_else(|| fallback_uri.clone());
            hits.push(GraphSearchHit {
                uri,
                scope: GraphSearchScope::Constant,
                kind: "avm2_string_const".to_owned(),
                snippet: centered_utf8_snippet(text, span.byte_start, span.byte_end, 120),
                line: Some(sidx),
                column: Some(col),
                score: calibrate_name_score(text, span, 610, 540, 470),
            });
        }
        for (iidx, val_str) in matching_int_indices {
            let uri = attr
                .int_owners
                .get(&iidx)
                .cloned()
                .unwrap_or_else(|| fallback_uri.clone());
            hits.push(GraphSearchHit {
                uri,
                scope: GraphSearchScope::Constant,
                kind: "avm2_int_const".to_owned(),
                snippet: format!("int#{iidx} = {val_str}"),
                line: Some(iidx),
                column: Some(1),
                score: 520,
            });
        }
        for (uidx, val_str) in matching_uint_indices {
            let uri = attr
                .uint_owners
                .get(&uidx)
                .cloned()
                .unwrap_or_else(|| fallback_uri.clone());
            hits.push(GraphSearchHit {
                uri,
                scope: GraphSearchScope::Constant,
                kind: "avm2_uint_const".to_owned(),
                snippet: format!("uint#{uidx} = {val_str}"),
                line: Some(uidx),
                column: Some(1),
                score: 520,
            });
        }
        for (didx, val_str) in matching_dbl_indices {
            let uri = attr
                .double_owners
                .get(&didx)
                .cloned()
                .unwrap_or_else(|| fallback_uri.clone());
            hits.push(GraphSearchHit {
                uri,
                scope: GraphSearchScope::Constant,
                kind: "avm2_double_const".to_owned(),
                snippet: format!("double#{didx} = {val_str}"),
                line: Some(didx),
                column: Some(1),
                score: 510,
            });
        }
    }

    // 4B. AVM1 Constants (ConstantPool, Push literals, GetUrl, GotoLabel) attributed to exact As2Unit
    let swf_v = movie.container.header.version;
    let cp = movie.legacy_codepage;
    for unit_entry in &movie.as2_units {
        let Some(cluster) = movie.avm1_clusters.get(unit_entry.cluster_idx) else {
            continue;
        };
        let Some(entry) = cluster.entries.get(unit_entry.entry_idx) else {
            continue;
        };
        let Some(ref cfg) = cluster.cfg else {
            continue;
        };
        let unit_uri: AfdecUri = unit_entry.uri.clone().into();
        let pcs = collect_entry_reachable_pcs(cfg, entry.entry_offset);
        let mut seen_unit_consts: FxHashSet<String> = FxHashSet::default();

        let mut check_const_str = |val: &str, pc: u32, kind: &str| {
            if val.is_empty() {
                return;
            }
            if let Some(span) = matcher.find_match(val) {
                if seen_unit_consts.insert(format!("{kind}:{val}")) {
                    let col = char_col_at(val, span.byte_start);
                    hits.push(GraphSearchHit {
                        uri: unit_uri.clone(),
                        scope: GraphSearchScope::Constant,
                        kind: kind.to_owned(),
                        snippet: centered_utf8_snippet(val, span.byte_start, span.byte_end, 120),
                        line: Some(pc),
                        column: Some(col),
                        score: calibrate_name_score(val, span, 600, 530, 460),
                    });
                }
            }
        };

        for pc in pcs {
            let Some(dec) = cfg.instructions.get(&pc) else {
                continue;
            };
            match &dec.action {
                Action::ConstantPool(pool) => {
                    for s in pool {
                        let decoded = decode_avm1_bytes(s.raw_bytes(), swf_v, cp);
                        check_const_str(&decoded, pc, "avm1_cpool_string");
                    }
                }
                Action::Push(vals) => {
                    for pv in vals {
                        match pv {
                            PushValue::String(s) => {
                                let decoded = decode_avm1_bytes(s.raw_bytes(), swf_v, cp);
                                check_const_str(&decoded, pc, "avm1_push_string");
                            }
                            PushValue::Int(v) => {
                                let st = v.to_string();
                                check_const_str(&st, pc, "avm1_push_number");
                            }
                            PushValue::Float(bits) => {
                                let f = f32::from_bits(*bits);
                                if f.is_finite() {
                                    check_const_str(&f.to_string(), pc, "avm1_push_number");
                                }
                            }
                            PushValue::Double(bits) => {
                                let f = f64::from_bits(*bits);
                                if f.is_finite() {
                                    check_const_str(&f.to_string(), pc, "avm1_push_number");
                                }
                            }
                            _ => {}
                        }
                    }
                }
                Action::GetUrl { url, target } => {
                    let u = decode_avm1_bytes(url.raw_bytes(), swf_v, cp);
                    let t = decode_avm1_bytes(target.raw_bytes(), swf_v, cp);
                    check_const_str(&u, pc, "avm1_url_const");
                    check_const_str(&t, pc, "avm1_url_const");
                }
                Action::GotoLabel(lbl) => {
                    let l = decode_avm1_bytes(lbl.raw_bytes(), swf_v, cp);
                    check_const_str(&l, pc, "avm1_label_const");
                }
                _ => {}
            }
        }
    }

    hits
}

#[derive(Default)]
struct AbcConstantAttribution {
    string_owners: FxHashMap<u32, AfdecUri>,
    int_owners: FxHashMap<u32, AfdecUri>,
    uint_owners: FxHashMap<u32, AfdecUri>,
    double_owners: FxHashMap<u32, AfdecUri>,
}

fn default_real_abc_uri(movie_alias: &str, abc: &AbcFileSnapshot) -> AfdecUri {
    if let Some(first_cls) = list_classes(abc).first() {
        return AfdecUri::as3(movie_alias, &first_cls.qname, None);
    }
    AfdecUri::as3(movie_alias, format!("__script_{}_0", abc.abc_id.0), None)
}

fn build_abc_constant_attribution(
    movie_alias: &str,
    abc: &AbcFileSnapshot,
    want_strings: &FxHashMap<u32, MatchSpan>,
) -> AbcConstantAttribution {
    let mut attr = AbcConstantAttribution::default();
    let mut method_to_uri: FxHashMap<u32, AfdecUri> = FxHashMap::default();

    let record_mn = |mn_idx: u32, owner: &AfdecUri, map: &mut FxHashMap<u32, AfdecUri>| {
        if mn_idx == 0 {
            return;
        }
        if let Ok(Some(mn)) = abc.cpool.get_multiname(mn_idx) {
            match mn {
                MultinameInfo::QName { ns, name } | MultinameInfo::QNameA { ns, name } => {
                    if want_strings.contains_key(name) {
                        map.entry(*name).or_insert_with(|| owner.clone());
                    }
                    if let Ok(Some(ns_info)) = abc.cpool.get_namespace(*ns) {
                        if want_strings.contains_key(&ns_info.name) {
                            map.entry(ns_info.name).or_insert_with(|| owner.clone());
                        }
                    }
                }
                MultinameInfo::RTQName { name } | MultinameInfo::RTQNameA { name } => {
                    if want_strings.contains_key(name) {
                        map.entry(*name).or_insert_with(|| owner.clone());
                    }
                }
                MultinameInfo::Multiname { name, ns_set }
                | MultinameInfo::MultinameA { name, ns_set } => {
                    if want_strings.contains_key(name) {
                        map.entry(*name).or_insert_with(|| owner.clone());
                    }
                    if let Ok(Some(set)) = abc.cpool.get_ns_set(*ns_set) {
                        for &nsi in set.as_slice() {
                            if let Ok(Some(ns_info)) = abc.cpool.get_namespace(nsi) {
                                if want_strings.contains_key(&ns_info.name) {
                                    map.entry(ns_info.name).or_insert_with(|| owner.clone());
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    };

    for cidx in 0..abc.instances.len().min(abc.classes.len()) {
        let inst = &abc.instances[cidx];
        let cls = &abc.classes[cidx];
        let (ns_uri, cname, _) = extract_qname_parts(abc, inst.name);
        let qname = if ns_uri.is_empty() {
            cname.as_str().to_owned()
        } else {
            format!("{ns_uri}.{cname}")
        };
        let cls_uri = AfdecUri::as3(movie_alias, &qname, None);
        record_mn(inst.name, &cls_uri, &mut attr.string_owners);
        record_mn(inst.super_name, &cls_uri, &mut attr.string_owners);

        method_to_uri
            .entry(inst.iinit)
            .or_insert_with(|| AfdecUri::as3(movie_alias, &qname, Some("constructor".to_owned())));
        method_to_uri
            .entry(cls.cinit)
            .or_insert_with(|| AfdecUri::as3(movie_alias, &qname, Some("cinit".to_owned())));

        for tr in inst.traits.iter().chain(cls.traits.iter()) {
            let (_, lname, _) = extract_qname_parts(abc, tr.name);
            let tr_uri = match tr.data {
                TraitData::Getter { method, .. } => {
                    let u = AfdecUri::as3(movie_alias, &qname, Some(format!("get:{lname}")));
                    method_to_uri.entry(method).or_insert_with(|| u.clone());
                    u
                }
                TraitData::Setter { method, .. } => {
                    let u = AfdecUri::as3(movie_alias, &qname, Some(format!("set:{lname}")));
                    method_to_uri.entry(method).or_insert_with(|| u.clone());
                    u
                }
                TraitData::Method { method, .. } => {
                    let u = AfdecUri::as3(movie_alias, &qname, Some(lname.as_str().to_owned()));
                    method_to_uri.entry(method).or_insert_with(|| u.clone());
                    u
                }
                TraitData::Function { function, .. } => {
                    let u = AfdecUri::as3(movie_alias, &qname, Some(lname.as_str().to_owned()));
                    method_to_uri.entry(function).or_insert_with(|| u.clone());
                    u
                }
                TraitData::Slot { vindex, vkind, .. } | TraitData::Const { vindex, vkind, .. } => {
                    match vkind {
                        Some(ConstantKind::Utf8) => {
                            attr.string_owners
                                .entry(vindex)
                                .or_insert_with(|| cls_uri.clone());
                        }
                        Some(ConstantKind::Int) => {
                            attr.int_owners
                                .entry(vindex)
                                .or_insert_with(|| cls_uri.clone());
                        }
                        Some(ConstantKind::Uint) => {
                            attr.uint_owners
                                .entry(vindex)
                                .or_insert_with(|| cls_uri.clone());
                        }
                        Some(ConstantKind::Double) => {
                            attr.double_owners
                                .entry(vindex)
                                .or_insert_with(|| cls_uri.clone());
                        }
                        _ => {}
                    }
                    cls_uri.clone()
                }
                _ => cls_uri.clone(),
            };
            record_mn(tr.name, &tr_uri, &mut attr.string_owners);
        }
    }

    for (sidx, script) in abc.scripts.iter().enumerate() {
        let pseudo = format!("__script_{}_{}", abc.abc_id.0, sidx);
        let suri = AfdecUri::as3(movie_alias, &pseudo, None);
        method_to_uri.entry(script.init).or_insert_with(|| suri.clone());
        for tr in &script.traits {
            match tr.data {
                TraitData::Method { method, .. }
                | TraitData::Getter { method, .. }
                | TraitData::Setter { method, .. } => {
                    method_to_uri.entry(method).or_insert_with(|| suri.clone());
                }
                TraitData::Function { function, .. } => {
                    method_to_uri
                        .entry(function)
                        .or_insert_with(|| suri.clone());
                }
                _ => {}
            }
        }
    }

    let mut closure_parents: Vec<(u32, AfdecUri)> = Vec::new();
    for body in &abc.bodies {
        let Some(owner_uri) = method_to_uri.get(&body.method_idx).cloned() else {
            continue;
        };
        let Ok(insns) = decode_instructions(body.code_bytes(&abc.backing_bytes)) else {
            continue;
        };
        for ins in &insns {
            match ins.op {
                Avm2Op::PushString(sidx) | Avm2Op::DebugFile(sidx) => {
                    if want_strings.contains_key(&sidx) {
                        attr.string_owners
                            .entry(sidx)
                            .or_insert_with(|| owner_uri.clone());
                    }
                }
                Avm2Op::Debug { name, .. } => {
                    if want_strings.contains_key(&name) {
                        attr.string_owners
                            .entry(name)
                            .or_insert_with(|| owner_uri.clone());
                    }
                }
                Avm2Op::PushInt(i) => {
                    attr.int_owners
                        .entry(i)
                        .or_insert_with(|| owner_uri.clone());
                }
                Avm2Op::PushUint(u) => {
                    attr.uint_owners
                        .entry(u)
                        .or_insert_with(|| owner_uri.clone());
                }
                Avm2Op::PushDouble(d) => {
                    attr.double_owners
                        .entry(d)
                        .or_insert_with(|| owner_uri.clone());
                }
                Avm2Op::NewFunction(midx) => {
                    closure_parents.push((midx, owner_uri.clone()));
                }
                Avm2Op::GetLex(mn)
                | Avm2Op::FindPropStrict(mn)
                | Avm2Op::FindProperty(mn)
                | Avm2Op::GetProperty(mn)
                | Avm2Op::SetProperty(mn)
                | Avm2Op::InitProperty(mn)
                | Avm2Op::GetSuper(mn)
                | Avm2Op::SetSuper(mn)
                | Avm2Op::DeleteProperty(mn)
                | Avm2Op::Coerce(mn)
                | Avm2Op::AsType(mn)
                | Avm2Op::IsType(mn)
                | Avm2Op::CallProperty { multiname: mn, .. }
                | Avm2Op::CallPropLex { multiname: mn, .. }
                | Avm2Op::CallPropVoid { multiname: mn, .. }
                | Avm2Op::CallSuper { multiname: mn, .. }
                | Avm2Op::CallSuperVoid { multiname: mn, .. }
                | Avm2Op::ConstructProp { multiname: mn, .. } => {
                    record_mn(mn, &owner_uri, &mut attr.string_owners);
                }
                _ => {}
            }
        }
    }
    for (midx, parent_uri) in closure_parents {
        if let Some((_, body)) = abc.body_for_method(midx) {
            if let Ok(insns) = decode_instructions(body.code_bytes(&abc.backing_bytes)) {
                for ins in &insns {
                    if let Avm2Op::PushString(sidx) = ins.op {
                        if want_strings.contains_key(&sidx) {
                            attr.string_owners
                                .entry(sidx)
                                .or_insert_with(|| parent_uri.clone());
                        }
                    }
                }
            }
        }
    }

    attr
}

// ============================================================================
// 5. FrameLabel Scope (Stage + All Nested DefineSprite Timelines + Tag 86)
// ============================================================================

fn search_movie_frame_labels(movie: &MovieSnapshot, matcher: &TextMatcher) -> Vec<GraphSearchHit> {
    let mut hits = Vec::new();
    let mut seen_stage_labels: FxHashSet<(u16, String)> = FxHashSet::default();

    let mut tl_owners: Vec<CharacterId> = movie.timelines.keys().copied().collect();
    tl_owners.sort_unstable();
    for owner in tl_owners {
        let tl = &movie.timelines[&owner];
        let uri = symbol_or_stage_uri(&movie.alias, owner);
        for lbl in &tl.labels {
            if owner.is_stage() {
                seen_stage_labels.insert((lbl.frame, lbl.name.clone()));
            }
            if let Some(span) = matcher.find_match(&lbl.name) {
                let kind = if lbl.is_anchor {
                    "frame_anchor"
                } else {
                    "frame_label"
                };
                hits.push(GraphSearchHit {
                    uri: uri.clone(),
                    scope: GraphSearchScope::FrameLabel,
                    kind: kind.to_owned(),
                    snippet: format!("frame {}: `{}`", lbl.frame, lbl.name),
                    line: Some(u32::from(lbl.frame)),
                    column: Some(char_col_at(&lbl.name, span.byte_start)),
                    score: calibrate_name_score(&lbl.name, span, 620, 540, 460),
                });
            }
        }
    }

    let stage_uri = AfdecUri::stage(&movie.alias);
    for (frame, name) in &movie.scene_frame_labels {
        if !seen_stage_labels.insert((*frame, name.clone())) {
            continue;
        }
        if let Some(span) = matcher.find_match(name) {
            hits.push(GraphSearchHit {
                uri: stage_uri.clone(),
                scope: GraphSearchScope::FrameLabel,
                kind: "scene_label".to_owned(),
                snippet: format!("scene/frame {frame}: `{name}`"),
                line: Some(u32::from(*frame)),
                column: Some(char_col_at(name, span.byte_start)),
                score: calibrate_name_score(name, span, 610, 530, 450),
            });
        }
    }

    hits
}

// ============================================================================
// 6. Asset Scope (Fonts, Bitmaps, Sounds, Videos, Raw & Zlib BinaryData)
// ============================================================================

fn search_movie_assets(movie: &MovieSnapshot, matcher: &TextMatcher) -> Vec<GraphSearchHit> {
    let mut hits = Vec::new();
    let raw = movie.container.raw.as_slice();

    let mut cids: Vec<CharacterId> = movie
        .symbols
        .iter()
        .filter_map(|(&cid, e)| {
            matches!(
                e.kind,
                SymbolKind::Font
                    | SymbolKind::Bitmap
                    | SymbolKind::Sound
                    | SymbolKind::Video
                    | SymbolKind::BinaryData
            )
            .then_some(cid)
        })
        .collect();
    cids.sort_unstable();

    for cid in cids {
        let entry = movie.symbols[&cid];
        let asset_uri = match entry.kind {
            SymbolKind::Font => AfdecUri {
                movie: movie.alias.clone(),
                entity: EntityTarget::Asset {
                    kind: AssetUriKind::Font,
                    id: cid,
                },
            },
            SymbolKind::Bitmap => AfdecUri {
                movie: movie.alias.clone(),
                entity: EntityTarget::Asset {
                    kind: AssetUriKind::Bitmap,
                    id: cid,
                },
            },
            SymbolKind::Sound => AfdecUri {
                movie: movie.alias.clone(),
                entity: EntityTarget::Asset {
                    kind: AssetUriKind::Sound,
                    id: cid,
                },
            },
            SymbolKind::Video => AfdecUri {
                movie: movie.alias.clone(),
                entity: EntityTarget::Asset {
                    kind: AssetUriKind::Video,
                    id: cid,
                },
            },
            SymbolKind::BinaryData => AfdecUri {
                movie: movie.alias.clone(),
                entity: EntityTarget::Binary(cid),
            },
            _ => AfdecUri::symbol_id(&movie.alias, cid),
        };

        if entry.kind == SymbolKind::Font {
            if let Some(fname) = movie.font_names.get(&cid) {
                if let Some(span) = matcher.find_match(fname) {
                    hits.push(GraphSearchHit {
                        uri: asset_uri.clone(),
                        scope: GraphSearchScope::Asset,
                        kind: "font".to_owned(),
                        snippet: format!("Font `{fname}` (CharacterId({}))", cid.0),
                        line: None,
                        column: Some(char_col_at(fname, span.byte_start)),
                        score: calibrate_name_score(fname, span, 620, 540, 460),
                    });
                    continue;
                }
            }
        }

        if entry.kind == SymbolKind::BinaryData {
            if let Some(slot) = movie.container.tags.get(entry.tag_index) {
                if let TagPayload::Parsed(ref typed) = slot.payload {
                    if let TypedTag::DefineBinaryData(ref bd) = **typed {
                        let bytes = bd.data.as_slice(raw);
                        if let Some((offset, col, snip, kind_tag)) =
                            scan_binary_payload_for_text(bytes, movie.legacy_codepage, matcher)
                        {
                            hits.push(GraphSearchHit {
                                uri: asset_uri.clone(),
                                scope: GraphSearchScope::Asset,
                                kind: kind_tag.to_owned(),
                                snippet: snip,
                                line: Some(offset),
                                column: Some(col),
                                score: 510,
                            });
                            continue;
                        }
                    }
                }
            }
        }

        let mut desc = asset_uri.to_string();
        if let Some(cls) = movie.as3_symbol_bindings.get(&cid) {
            desc.push(' ');
            desc.push_str(cls);
        }
        if let Some(exps) = movie.as2_exports.get(&cid) {
            for e in exps {
                desc.push(' ');
                desc.push_str(e);
            }
        }
        if let Some(span) = matcher.find_match(&desc) {
            hits.push(GraphSearchHit {
                uri: asset_uri,
                scope: GraphSearchScope::Asset,
                kind: format_symbol_kind(entry.kind).to_owned(),
                snippet: desc.clone(),
                line: None,
                column: Some(char_col_at(&desc, span.byte_start)),
                score: calibrate_name_score(&desc, span, 580, 500, 430),
            });
        }
    }

    hits
}

fn scan_binary_payload_for_text(
    bytes: &[u8],
    codepage: afdec_swf::SwfCodepage,
    matcher: &TextMatcher,
) -> Option<(u32, u32, String, &'static str)> {
    if bytes.is_empty() {
        return None;
    }
    let raw_text = match std::str::from_utf8(bytes) {
        Ok(s) => s.to_owned(),
        Err(_) => codepage.decode_display(bytes),
    };
    if let Some(span) = matcher.find_match(&raw_text) {
        let col = char_col_at(&raw_text, span.byte_start);
        return Some((
            span.byte_start as u32,
            col,
            centered_utf8_snippet(&raw_text, span.byte_start, span.byte_end, 140),
            "binary_data",
        ));
    }

    if bytes.len() >= 2 && bytes[0] == 0x78 {
        if let Ok(inflated) = decompress_zlib_payload(bytes, 16 * 1024 * 1024) {
            let inf_txt = match std::str::from_utf8(&inflated) {
                Ok(s) => s.to_owned(),
                Err(_) => codepage.decode_display(&inflated),
            };
            if let Some(span) = matcher.find_match(&inf_txt) {
                let col = char_col_at(&inf_txt, span.byte_start);
                return Some((
                    span.byte_start as u32,
                    col,
                    centered_utf8_snippet(&inf_txt, span.byte_start, span.byte_end, 140),
                    "binary_data_zlib",
                ));
            }
        }
    }

    None
}

// ============================================================================
// Scoring & Formatting Helpers
// ============================================================================

#[inline]
fn char_col_at(s: &str, byte_offset: usize) -> u32 {
    let clamped = afdec_core::floor_char_boundary(s, byte_offset);
    (s[..clamped].chars().count() as u32).saturating_add(1)
}

fn calibrate_name_score(
    haystack: &str,
    span: MatchSpan,
    exact_score: u32,
    prefix_or_leaf_score: u32,
    substr_score: u32,
) -> u32 {
    if span.byte_start == 0 && span.byte_end == haystack.len() {
        return exact_score;
    }
    if span.byte_end == haystack.len()
        && span.byte_start > 0
        && haystack.as_bytes()[span.byte_start - 1] == b'.'
    {
        return exact_score.saturating_sub(15);
    }
    if span.byte_start == 0 || is_word_bounded_match(haystack, span) {
        return prefix_or_leaf_score;
    }
    substr_score
}

fn is_word_bounded_match(haystack: &str, span: MatchSpan) -> bool {
    let is_ident_byte = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b == b'$';
    let bytes = haystack.as_bytes();
    let left_ok = span.byte_start == 0 || !is_ident_byte(bytes[span.byte_start - 1]);
    let right_ok = span.byte_end >= bytes.len() || !is_ident_byte(bytes[span.byte_end]);
    left_ok && right_ok
}

fn trimmed_snippet(line_text: &str, match_start: usize, match_end: usize) -> String {
    let trimmed_start = line_text.trim_start();
    let lead_bytes = line_text.len().saturating_sub(trimmed_start.len());
    let clean = trimmed_start.trim_end();
    let s = match_start.saturating_sub(lead_bytes).min(clean.len());
    let e = match_end.saturating_sub(lead_bytes).min(clean.len()).max(s);
    centered_utf8_snippet(clean, s, e, 140)
}

fn symbol_or_stage_uri(movie_alias: &str, cid: CharacterId) -> AfdecUri {
    if cid.is_stage() {
        AfdecUri::stage(movie_alias)
    } else {
        AfdecUri::symbol_id(movie_alias, cid)
    }
}

fn decode_avm1_bytes(raw: &[u8], swf_version: u8, codepage: afdec_swf::SwfCodepage) -> String {
    if swf_version <= 5 {
        codepage.decode_display(raw)
    } else {
        match std::str::from_utf8(raw) {
            Ok(s) => s.to_owned(),
            Err(_) => codepage.decode_display(raw),
        }
    }
}

fn format_symbol_kind(kind: SymbolKind) -> &'static str {
    match kind {
        SymbolKind::Stage => "stage",
        SymbolKind::Sprite => "sprite",
        SymbolKind::Button => "button",
        SymbolKind::Shape => "shape",
        SymbolKind::MorphShape => "morph_shape",
        SymbolKind::EditText => "edit_text",
        SymbolKind::StaticText => "static_text",
        SymbolKind::Bitmap => "bitmap",
        SymbolKind::Sound => "sound",
        SymbolKind::Font => "font",
        SymbolKind::BinaryData => "binary_data",
        SymbolKind::Video => "video",
        SymbolKind::ImportedExternal => "imported_external",
    }
}
