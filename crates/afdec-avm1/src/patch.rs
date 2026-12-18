//! AVM1 structural micro-patch primitives (`docs/spec/03-dual-vm-ir-dialect-and-verifier.md` §3):
//! - [`avm1_wrap_method`]: preserves original named/prototype/class function under a unique
//!   `__afdec_orig_<name>_<n>` slot and generates a `Before` / `After` / `Around` wrapper
//!   forwarding `this` + `arguments`;
//! - [`avm1_patch_constant`]: in-place scalar/string `ActionPush` replacement (resolving
//!   `Constant8`/`Constant16` without shifting `ConstantPool` indices) with full branch & nested
//!   block size relocation;
//! - [`avm1_inject_frame_script`]: safely attaches/prepends/appends/replaces a frame `DoAction`
//!   while keeping any `Tag 253` cross-tag `TimelineCodeCluster` intact with zero byte drift;
//! - [`avm1_replace_basic_block`]: replaces a single-entry CFG basic-block range with `raw_actions`
//!   assembly or `Afdec-AS2` statements, enforcing abstract operand stack-delta consistency and
//!   static AVM1 verification.

use crate::action::{decode_action_at, encode_action, Action, PushValue};
use crate::ast::{
    As2Item, As2Program, AssignOp, ClassMember, Expr, FnDecl, Ident, ParamDecl, Stmt,
    VarDeclarator,
};
use crate::cfg::{Avm1BlockId, Avm1Cfg, ClusterEntry, ClusterEntryKind, TimelineVirtualView};
use crate::cluster::{
    extract_clusters_from_swf, write_entry_bytes_to_swf, TimelineCodeCluster, WritebackOptions,
};
use crate::compile::codegen::Codegen;
use crate::compile::cpool::plan_and_lower_constant_pool;
use crate::compile::relax::{relax_and_encode, BlockHeaderKind, BlockPart, SymItem};
use crate::compile::{compile_as2_program, CompileOptions};
use crate::error::As2DialectError;
use crate::lift::lift_cluster_entry;
use crate::printer::print_as2_expr;
use crate::string::Avm1String;
use crate::syntax::{parse_as2_program_with_codepage, parse_as2_stmts};
use crate::verify::{verify_actions, verify_swf_avm1};
use afdec_core::{AfdecUri, As2Target, CharacterId, Diagnostic, SourceSpan, TagSlotId, VerifyReport};
use afdec_swf::{tag_code, verify_container, PayloadSlice, SwfContainer, TagPayload, TagSlot, TypedTag};
use rustc_hash::{FxHashMap, FxHashSet};

/// Wrapping mode for [`avm1_wrap_method`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Avm1WrapMode {
    Before { before_stmts: String },
    After {
        result_var: Option<String>,
        after_stmts: String,
    },
    Around {
        orig_alias: Option<String>,
        wrapper_body: String,
    },
}

/// Scalar/string constant value for [`avm1_patch_constant`].
#[derive(Debug, Clone, PartialEq)]
pub enum Avm1ConstantValue {
    Int(i32),
    Number(f64),
    String(String),
    Bool(bool),
}

/// Selector locating which `ActionPush` constant(s) to replace in [`avm1_patch_constant`].
#[derive(Debug, Clone, PartialEq)]
pub enum Avm1ConstantSelector {
    BytecodeOffset {
        offset: u32,
        push_item_index: Option<usize>,
    },
    MatchValue {
        expected: Avm1ConstantValue,
        occurrence: Option<usize>,
    },
}

/// Injection position for [`avm1_inject_frame_script`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Avm1FrameInjectPlacement {
    Prepend,
    Append,
    Replace,
}

/// Basic-block range selector for [`avm1_replace_basic_block`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Avm1BlockRange {
    BlockIds { start_block: u32, end_block: u32 },
    BytecodeSpan { start_offset: u32, end_offset: u32 },
}

/// Replacement payload for [`avm1_replace_basic_block`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Avm1BlockPayload {
    /// Inline `raw_actions` assembly (supports `@bb<id>` and `@next` branch targets).
    Asm(String),
    /// High-level `Afdec-AS2` statements.
    Statements(String),
}

/// Outcome returned by AVM1 structural micro-patch operations.
#[derive(Debug, Clone)]
pub struct Avm1PatchOutcome {
    pub target: As2Target,
    pub created_bridge_name: Option<String>,
    pub verify_report: VerifyReport,
    pub detail: String,
}

// ============================================================================
// 1. wrap_method
// ============================================================================

/// Wraps a named function, prototype/member function assignment, or AS2 class method inside
/// `target`, preserving the original implementation under a unique `__afdec_orig_<name>_<n>`
/// binding and forwarding `this` + `arguments`.
pub fn avm1_wrap_method(
    container: &mut SwfContainer,
    clusters: &mut Vec<TimelineCodeCluster>,
    target: &As2Target,
    fn_name: &str,
    mode: &Avm1WrapMode,
    movie_alias: &str,
) -> Result<Avm1PatchOutcome, As2DialectError> {
    let mut working_container = container.clone();
    let mut working_clusters = clusters.clone();

    let (cl_idx, entry) = find_cluster_entry(&working_clusters, target)?;
    let mut prog = lift_cluster_entry(&working_clusters[cl_idx], &entry);

    let sanitized = sanitize_as2_ident(fn_name);
    let bridge_name = allocate_unique_as2_bridge_name(&prog, &sanitized);

    let wrapped = wrap_function_in_program(&mut prog, fn_name, &bridge_name, mode)?;
    if !wrapped {
        return Err(As2DialectError::Compile {
            span: None,
            message: format!("AVM1 function/method `{fn_name}` not found in entry `{target}`"),
        });
    }

    let swf_version = working_container.header.version;
    let uri = AfdecUri::as2(movie_alias, target.clone());
    let is_cross_tag = working_clusters[cl_idx].is_cross_tag();
    let compiled = compile_as2_program(
        &prog,
        CompileOptions {
            swf_version,
            use_constant_pool: swf_version >= 5,
            deobfuscate: is_cross_tag,
        },
        &uri,
    )?;

    write_entry_bytes_to_swf(
        &mut working_container,
        &mut working_clusters[cl_idx],
        target,
        compiled.bytes,
        WritebackOptions {
            deobfuscate: is_cross_tag,
        },
    )?;

    let refreshed_clusters = extract_clusters_from_swf(&mut working_container)?;
    let verify_report = verify_container_and_avm1(&working_container, movie_alias)?;

    *container = working_container;
    *clusters = refreshed_clusters;
    Ok(Avm1PatchOutcome {
        target: target.clone(),
        created_bridge_name: Some(bridge_name.clone()),
        verify_report,
        detail: format!("wrapped AVM1 `{fn_name}` in `{target}` (preserved as `{bridge_name}`)"),
    })
}

// ============================================================================
// 2. patch_constant
// ============================================================================

/// Replaces scalar or string constant operand(s) inside `target` without altering control flow
/// or shifting existing `ActionConstantPool` indices, automatically relocating branch offsets and
/// nested block sizes (`DefineFunction`, `DefineFunction2`, `With`, `Try`).
pub fn avm1_patch_constant(
    container: &mut SwfContainer,
    clusters: &mut Vec<TimelineCodeCluster>,
    target: &As2Target,
    selector: &Avm1ConstantSelector,
    new_val: &Avm1ConstantValue,
    movie_alias: &str,
) -> Result<Avm1PatchOutcome, As2DialectError> {
    let mut working_container = container.clone();
    let mut working_clusters = clusters.clone();
    let (cl_idx, entry) = find_cluster_entry(&working_clusters, target)?;
    let is_cross_tag = working_clusters[cl_idx].is_cross_tag();
    let owner = working_clusters[cl_idx].timeline_owner;

    if is_cross_tag {
        let replaced_count = patch_constant_in_cross_tag_cluster(
            &mut working_container,
            &working_clusters[cl_idx],
            &entry,
            selector,
            new_val,
        )?;
        let refreshed_clusters = extract_clusters_from_swf(&mut working_container)?;
        let verify_report = verify_container_and_avm1(&working_container, movie_alias)?;
        *container = working_container;
        *clusters = refreshed_clusters;
        return Ok(Avm1PatchOutcome {
            target: target.clone(),
            created_bridge_name: None,
            verify_report,
            detail: format!("patched {replaced_count} AVM1 constant(s) in cross-tag `{target}`"),
        });
    }

    // Single-slot entry: decode into relocatable symbolic stream preserving all nested block sizes.
    let raw_entry_bytes = extract_entry_raw_bytes(&working_container, owner, &entry)?;
    let mut sym = decode_bytes_to_sym_items(&raw_entry_bytes)?;

    let mut active_cpool: Vec<Avm1String> = Vec::new();
    let mut replaced_count = 0usize;
    let mut matched_idx = 0usize;

    for (item_off, item) in &mut sym.items_with_offsets {
        match item {
            SymItem::Action(Action::ConstantPool(pool)) => {
                active_cpool = pool.clone();
            }
            SymItem::Action(Action::Push(vals)) => match selector {
                Avm1ConstantSelector::BytecodeOffset {
                    offset,
                    push_item_index,
                } => {
                    if *item_off == *offset {
                        let idx = push_item_index.unwrap_or(0);
                        let vlen = vals.len();
                        let slot = vals.get_mut(idx).ok_or_else(|| As2DialectError::Compile {
                            span: None,
                            message: format!(
                                "push_item_index {idx} out of bounds at offset {offset} (len={vlen})"
                            ),
                        })?;
                        *slot = build_avm1_push_value(new_val, &active_cpool);
                        replaced_count += 1;
                    }
                }
                Avm1ConstantSelector::MatchValue {
                    expected,
                    occurrence,
                } => {
                    for pv in vals.iter_mut() {
                        if let Some(found) = resolve_push_value(pv, &active_cpool) {
                            if avm1_const_matches(&found, expected) {
                                if occurrence.map_or(true, |want| want == matched_idx) {
                                    *pv = build_avm1_push_value(new_val, &active_cpool);
                                    replaced_count += 1;
                                }
                                matched_idx += 1;
                            }
                        }
                    }
                }
            },
            _ => {}
        }
    }

    if replaced_count == 0 {
        return Err(As2DialectError::Compile {
            span: None,
            message: format!(
                "no matching AVM1 constant found for selector {selector:?} in `{target}`"
            ),
        });
    }

    let sym_items: Vec<SymItem> = sym.items_with_offsets.into_iter().map(|(_, it)| it).collect();
    let relaxed = relax_and_encode(sym_items)?;
    let uri = AfdecUri::as2(movie_alias, target.clone());
    let act_rep = verify_actions(&relaxed.bytes, working_container.header.version, uri);
    if !act_rep.ok {
        return Err(As2DialectError::VerificationFailed { report: act_rep });
    }

    write_entry_bytes_to_swf(
        &mut working_container,
        &mut working_clusters[cl_idx],
        target,
        relaxed.bytes,
        WritebackOptions {
            deobfuscate: is_cross_tag,
        },
    )?;

    let refreshed_clusters = extract_clusters_from_swf(&mut working_container)?;
    let verify_report = verify_container_and_avm1(&working_container, movie_alias)?;

    *container = working_container;
    *clusters = refreshed_clusters;
    Ok(Avm1PatchOutcome {
        target: target.clone(),
        created_bridge_name: None,
        verify_report,
        detail: format!("patched {replaced_count} AVM1 constant(s) in `{target}`"),
    })
}

// ============================================================================
// 3. inject_frame_script
// ============================================================================

/// Safely injects `Afdec-AS2` statements onto 1-based `frame_1based` of `target_symbol`
/// (`CharacterId::STAGE` or a `DefineSprite`).
///
/// - If `frame_1based` has no `DoAction`, inserts a verified `DoAction` right before its `ShowFrame`;
/// - If `frame_1based` has a clean single-slot `DoAction`, merges (`Prepend`/`Append`/`Replace`) cleanly;
/// - If `frame_1based` has a `Tag 253` cross-tag protected `TimelineCodeCluster`, `Prepend` / `Append`
///   inserts a standalone verified `DoAction` strictly before/after the indivisible cluster in the
///   same frame so the protected cluster remains 100% zero-drift byte-identical!
pub fn avm1_inject_frame_script(
    container: &mut SwfContainer,
    clusters: &mut Vec<TimelineCodeCluster>,
    target_symbol: CharacterId,
    frame_1based: u16,
    placement: Avm1FrameInjectPlacement,
    source: &str,
    movie_alias: &str,
) -> Result<Avm1PatchOutcome, As2DialectError> {
    let mut working_container = container.clone();
    let mut working_clusters = clusters.clone();

    let frame_count = if target_symbol.is_stage() {
        working_container.header.frame_count
    } else {
        working_container
            .sprite(target_symbol)
            .map(|sp| sp.frame_count)
            .ok_or_else(|| As2DialectError::Compile {
                span: None,
                message: format!("DefineSprite({}) not found", target_symbol.0),
            })?
    };

    if frame_1based == 0 || frame_1based > frame_count.max(1) {
        return Err(As2DialectError::Compile {
            span: None,
            message: format!(
                "frame {frame_1based} out of range (1..={}) for symbol {}",
                frame_count.max(1),
                target_symbol.0
            ),
        });
    }

    let swf_version = working_container.header.version;
    let eff_cp = if swf_version <= 5 {
        working_container.detect_legacy_codepage()
    } else {
        afdec_swf::SwfCodepage::Utf8
    };
    let default_target = if target_symbol.is_stage() {
        As2Target::RootFrameAction {
            frame: frame_1based,
            action_index: 0,
        }
    } else {
        As2Target::SymbolFrameAction {
            symbol: target_symbol,
            frame: frame_1based,
            action_index: 0,
        }
    };
    let uri = AfdecUri::as2(movie_alias, default_target.clone());
    let parsed_source_prog = parse_as2_program_with_codepage(source, eff_cp)?;
    let compiled = compile_as2_program(
        &parsed_source_prog,
        CompileOptions {
            swf_version,
            use_constant_pool: swf_version >= 5,
            deobfuscate: false,
        },
        &uri,
    )?;

    // Ensure canonical empty 1-frame sprite `[End]` has a `ShowFrame` before `End`.
    if !target_symbol.is_stage() {
        let mut inserted_show = false;
        if let Some(sp) = working_container.sprite_mut(target_symbol) {
            let has_show = sp.sub_tags.iter().any(|t| t.code == tag_code::SHOW_FRAME);
            if !has_show && sp.frame_count >= 1 {
                let next_sid = next_slot_id_in(&sp.sub_tags);
                let end_pos = sp
                    .sub_tags
                    .iter()
                    .position(|t| t.code == tag_code::END)
                    .unwrap_or(sp.sub_tags.len());
                sp.sub_tags
                    .insert(end_pos, TagSlot::new_parsed(next_sid, TypedTag::ShowFrame));
                inserted_show = true;
            }
        }
        if inserted_show {
            working_container.mark_sprite_dirty(target_symbol);
        }
    }

    // Find existing DoAction cluster entry on `(target_symbol, frame_1based)`.
    let existing_entry_info = working_clusters.iter().enumerate().find_map(|(ci, cl)| {
        if cl.timeline_owner != target_symbol {
            return None;
        }
        cl.entries.iter().find_map(|e| {
            if let ClusterEntryKind::DoAction { frame, .. } = e.kind {
                if frame == frame_1based {
                    return Some((ci, e.clone(), cl.is_cross_tag()));
                }
            }
            None
        })
    });

    let result_target: As2Target;
    let detail: String;

    match existing_entry_info {
        None => {
            // Insert a fresh DoAction on `frame_1based` right before its ShowFrame, respecting
            // any multi-frame TimelineCodeCluster spanning across `show_idx`.
            let tags = timeline_tags_mut(&mut working_container, target_symbol)?;
            let next_sid = next_slot_id_in(tags);
            let insert_idx = resolve_cluster_safe_frame_insert_idx(tags, frame_1based, placement)?;
            let new_slot = TagSlot::new_parsed(
                next_sid,
                TypedTag::DoAction(PayloadSlice::from_owned(compiled.bytes)),
            );
            tags.insert(insert_idx, new_slot);
            if !target_symbol.is_stage() {
                working_container.mark_sprite_dirty(target_symbol);
            }
            result_target = default_target;
            detail = format!(
                "inserted new AVM1 DoAction on symbol {} frame {frame_1based}",
                target_symbol.0
            );
        }
        Some((ci, entry, true)) => {
            // Protected cross-tag cluster (e.g. Tag 253)!
            match placement {
                Avm1FrameInjectPlacement::Prepend | Avm1FrameInjectPlacement::Append => {
                    let member_set: FxHashSet<TagSlotId> =
                        working_clusters[ci].member_slots.iter().copied().collect();
                    let tags = timeline_tags_mut(&mut working_container, target_symbol)?;
                    let next_sid = next_slot_id_in(tags);
                    let first_pos = tags
                        .iter()
                        .position(|t| member_set.contains(&t.slot_id))
                        .unwrap_or(0);
                    let last_pos = tags
                        .iter()
                        .rposition(|t| member_set.contains(&t.slot_id))
                        .unwrap_or(first_pos);
                    let frame_start_idx = if frame_1based <= 1 {
                        0
                    } else {
                        find_nth_show_frame(tags, frame_1based - 1).map_or(0, |i| i + 1)
                    };
                    let show_idx = find_nth_show_frame(tags, frame_1based);
                    let clamp_file_attrs = |pos: usize, tags: &[TagSlot]| -> usize {
                        if pos == 0
                            && tags.first().map(|t| t.code) == Some(tag_code::FILE_ATTRIBUTES)
                        {
                            1.min(tags.len())
                        } else {
                            pos
                        }
                    };
                    let can_before = first_pos >= frame_start_idx;
                    let can_after = show_idx.is_none_or(|si| last_pos < si);
                    let end_cap = tags.len().saturating_sub(1);

                    let insert_idx = match placement {
                        Avm1FrameInjectPlacement::Prepend => {
                            if can_before {
                                clamp_file_attrs(first_pos, tags)
                            } else if can_after {
                                (last_pos + 1).min(end_cap)
                            } else {
                                return Err(As2DialectError::Compile {
                                    span: None,
                                    message: format!(
                                        "frame {frame_1based} on symbol {} is strictly enclosed inside a multi-frame Tag-253 cluster; use Replace to deobfuscate",
                                        target_symbol.0
                                    ),
                                });
                            }
                        }
                        Avm1FrameInjectPlacement::Append => {
                            if can_after {
                                (last_pos + 1).min(end_cap)
                            } else if can_before {
                                clamp_file_attrs(first_pos, tags)
                            } else {
                                return Err(As2DialectError::Compile {
                                    span: None,
                                    message: format!(
                                        "frame {frame_1based} on symbol {} is strictly enclosed inside a multi-frame Tag-253 cluster; use Replace to deobfuscate",
                                        target_symbol.0
                                    ),
                                });
                            }
                        }
                        Avm1FrameInjectPlacement::Replace => unreachable!(),
                    };
                    let new_slot = TagSlot::new_parsed(
                        next_sid,
                        TypedTag::DoAction(PayloadSlice::from_owned(compiled.bytes)),
                    );
                    tags.insert(insert_idx, new_slot);
                    if !target_symbol.is_stage() {
                        working_container.mark_sprite_dirty(target_symbol);
                    }
                    result_target = entry.target.clone();
                    detail = format!(
                        "injected standalone verified DoAction ({placement:?}) adjacent to protected Tag 253 cluster on symbol {} frame {frame_1based} (zero cluster byte drift)",
                        target_symbol.0
                    );
                }
                Avm1FrameInjectPlacement::Replace => {
                    write_entry_bytes_to_swf(
                        &mut working_container,
                        &mut working_clusters[ci],
                        &entry.target,
                        compiled.bytes,
                        WritebackOptions { deobfuscate: true },
                    )?;
                    result_target = entry.target.clone();
                    detail = format!(
                        "replaced protected DoAction cluster on symbol {} frame {frame_1based}",
                        target_symbol.0
                    );
                }
            }
        }
        Some((ci, entry, false)) => {
            match placement {
                Avm1FrameInjectPlacement::Replace => {
                    write_entry_bytes_to_swf(
                        &mut working_container,
                        &mut working_clusters[ci],
                        &entry.target,
                        compiled.bytes,
                        WritebackOptions { deobfuscate: false },
                    )?;
                    result_target = entry.target.clone();
                    detail = format!(
                        "replaced AVM1 frame script on symbol {} frame {frame_1based}",
                        target_symbol.0
                    );
                }
                Avm1FrameInjectPlacement::Prepend | Avm1FrameInjectPlacement::Append => {
                    // True zero-ripple injection: insert a standalone verified DoAction tag on
                    // `frame_1based` before/after existing DoAction tags so existing frame bytecode
                    // remains 100% byte-identical without unnecessary full-tag decompile/recompile.
                    let tags = timeline_tags_mut(&mut working_container, target_symbol)?;
                    let next_sid = next_slot_id_in(tags);
                    let insert_idx =
                        resolve_cluster_safe_frame_insert_idx(tags, frame_1based, placement)?;
                    let prior_da_count = {
                        let frame_start = if frame_1based <= 1 {
                            0
                        } else {
                            find_nth_show_frame(tags, frame_1based - 1).map_or(0, |i| i + 1)
                        };
                        tags[frame_start..insert_idx]
                            .iter()
                            .filter(|t| t.code == tag_code::DO_ACTION)
                            .count() as u32
                    };
                    let new_slot = TagSlot::new_parsed(
                        next_sid,
                        TypedTag::DoAction(PayloadSlice::from_owned(compiled.bytes)),
                    );
                    tags.insert(insert_idx, new_slot);
                    if !target_symbol.is_stage() {
                        working_container.mark_sprite_dirty(target_symbol);
                    }
                    result_target = if target_symbol.is_stage() {
                        As2Target::RootFrameAction {
                            frame: frame_1based,
                            action_index: prior_da_count,
                        }
                    } else {
                        As2Target::SymbolFrameAction {
                            symbol: target_symbol,
                            frame: frame_1based,
                            action_index: prior_da_count,
                        }
                    };
                    detail = format!(
                        "injected standalone verified AVM1 DoAction ({placement:?}) on symbol {} frame {frame_1based} (zero existing-tag byte drift)",
                        target_symbol.0
                    );
                }
            }
        }
    }

    let refreshed_clusters = extract_clusters_from_swf(&mut working_container)?;
    let verify_report = verify_container_and_avm1(&working_container, movie_alias)?;

    *container = working_container;
    *clusters = refreshed_clusters;
    Ok(Avm1PatchOutcome {
        target: result_target,
        created_bridge_name: None,
        verify_report,
        detail,
    })
}

// ============================================================================
// 4. replace_basic_block
// ============================================================================

/// Replaces a single-entry CFG basic-block range inside an AVM1 entry with `raw_actions` assembly
/// or `Afdec-AS2` statements, verifying abstract operand stack-delta compatibility and static AVM1
/// branch/pool/register invariants.
pub fn avm1_replace_basic_block(
    container: &mut SwfContainer,
    clusters: &mut Vec<TimelineCodeCluster>,
    target: &As2Target,
    range: &Avm1BlockRange,
    payload: &Avm1BlockPayload,
    movie_alias: &str,
) -> Result<Avm1PatchOutcome, As2DialectError> {
    let mut working_container = container.clone();
    let mut working_clusters = clusters.clone();
    let (cl_idx, entry) = find_cluster_entry(&working_clusters, target)?;
    let is_cross_tag = working_clusters[cl_idx].is_cross_tag();
    let owner = working_clusters[cl_idx].timeline_owner;
    let swf_version = working_container.header.version;
    let uri = AfdecUri::as2(movie_alias, target.clone());

    let raw_bytes = extract_entry_raw_bytes(&working_container, owner, &entry)?;
    let cfg = crate::cfg::build_standalone_cfg(&raw_bytes, swf_version);

    let (start_bid, end_bid) = match range {
        Avm1BlockRange::BlockIds {
            start_block,
            end_block,
        } => {
            if *start_block > *end_block || (*end_block as usize) >= cfg.blocks.len() {
                return Err(As2DialectError::Compile {
                    span: None,
                    message: format!(
                        "invalid AVM1 basic block range {}..={} (entry has {} blocks)",
                        start_block,
                        end_block,
                        cfg.blocks.len()
                    ),
                });
            }
            (Avm1BlockId(*start_block), Avm1BlockId(*end_block))
        }
        Avm1BlockRange::BytecodeSpan {
            start_offset,
            end_offset,
        } => {
            let sb = cfg.offset_to_block.get(start_offset).copied().ok_or_else(|| {
                As2DialectError::Compile {
                    span: None,
                    message: format!(
                        "start_offset {start_offset} does not align to any AVM1 basic block start"
                    ),
                }
            })?;
            let eb = cfg
                .blocks
                .iter()
                .find(|b| b.end_offset == *end_offset)
                .map(|b| b.id)
                .ok_or_else(|| As2DialectError::Compile {
                    span: None,
                    message: format!(
                        "end_offset {end_offset} does not align to any AVM1 basic block end"
                    ),
                })?;
            if sb.0 > eb.0 {
                return Err(As2DialectError::Compile {
                    span: None,
                    message: format!(
                        "inverted AVM1 basic block range {}..={}",
                        sb.0, eb.0
                    ),
                });
            }
            (sb, eb)
        }
    };

    let byte_start = cfg.blocks[start_bid.0 as usize].start_offset;
    let byte_end = cfg.blocks[end_bid.0 as usize].end_offset;

    // Single-entry check: reject external edges jumping strictly inside `(byte_start..byte_end)`.
    for (&from_pc, succs) in &cfg.folded_edges {
        if from_pc >= byte_start && from_pc < byte_end {
            continue;
        }
        for &tgt in succs {
            if tgt > byte_start && tgt < byte_end {
                return Err(As2DialectError::Compile {
                    span: None,
                    message: format!(
                        "external AVM1 instruction at offset {from_pc} branches into interior ({tgt}) of replaced block range [{byte_start}..{byte_end})"
                    ),
                });
            }
        }
    }

    // Lift original entry bytes into symbolic SymItem stream with offset tracking & label map.
    let sym = decode_bytes_to_sym_items(&raw_bytes)?;

    // Build external label bindings (`@bb<id>` and `@next`) referencing `sym.offset_to_label`.
    let mut ext_label_map: FxHashMap<String, u32> = FxHashMap::default();
    for blk in &cfg.blocks {
        if let Some(&lbl) = sym.offset_to_label.get(&blk.start_offset) {
            ext_label_map.insert(format!("@bb{}", blk.id.0), lbl);
        }
    }
    let next_lbl = sym
        .offset_to_label
        .get(&byte_end)
        .copied()
        .unwrap_or(sym.next_label);
    ext_label_map.insert("@next".to_owned(), next_lbl);

    let first_free_lbl = sym.next_label.max(next_lbl + 1);
    let first_free_blk = sym.next_block_id + 1;

    // Compile replacement fragment without introducing a conflicting ConstantPool header.
    let repl_pre_pool = match payload {
        Avm1BlockPayload::Asm(asm_src) => {
            let wrapped = format!("raw_actions(stack_in: 0, stack_out: 0) {{\n{asm_src}\n}}");
            let stmts = parse_as2_stmts(&wrapped)?;
            let rb = match stmts.into_iter().next() {
                Some(Stmt::RawActions(rb)) => rb,
                _ => {
                    return Err(As2DialectError::Compile {
                        span: None,
                        message: "failed to parse raw_actions block replacement".to_owned(),
                    });
                }
            };
            Codegen::new(swf_version).compile_raw_items_fragment(
                &rb.items,
                ext_label_map,
                first_free_lbl,
                first_free_blk,
            )?
        }
        Avm1BlockPayload::Statements(stmt_src) => {
            let stmts = parse_as2_stmts(stmt_src)?;
            let enclosing_fn2 = cfg
                .nested_regions
                .iter()
                .filter(|r| byte_start >= r.body_start && byte_end <= r.body_end)
                .filter_map(|r| match &r.kind {
                    crate::cfg::NestedRegionKind::Function2(hdr) => {
                        Some((r.body_end.saturating_sub(r.body_start), hdr))
                    }
                    _ => None,
                })
                .min_by_key(|(len, _)| *len)
                .map(|(_, hdr)| hdr);
            let cg = match enclosing_fn2 {
                Some(hdr) => Codegen::with_enclosing_fn2(swf_version, hdr),
                None => Codegen::new(swf_version),
            };
            cg.compile_stmts_fragment(&stmts, first_free_lbl, first_free_blk)?
        }
    };
    let (repl_sym_items, _) = plan_and_lower_constant_pool(repl_pre_pool, false);

    // Abstract stack-delta consistency check between original replaced range and replacement items.
    let orig_delta = compute_cfg_range_stack_delta(&cfg, byte_start, byte_end);
    let new_delta = compute_sym_items_stack_delta(&repl_sym_items);
    if let (Some(od), Some(nd)) = (orig_delta, new_delta) {
        if od != nd {
            let report = VerifyReport::from_diagnostics(
                1,
                0,
                vec![Diagnostic::error(
                    "AVM1_BLOCK_STACK_DELTA_MISMATCH",
                    uri.clone(),
                    format!(
                        "replaced AVM1 block range {}..={} has stack delta {od}, but replacement has stack delta {nd}",
                        start_bid.0, end_bid.0
                    ),
                )
                .with_bytecode_offset(byte_start)
                .with_fix_hint(format!(
                    "Adjust replacement block instructions so net operand stack delta equals {od}."
                ))],
            );
            return Err(As2DialectError::VerificationFailed { report });
        }
    }

    // Splice replacement SymItems in place of items inside `[byte_start..byte_end)`.
    let mut spliced: Vec<SymItem> = Vec::with_capacity(sym.items_with_offsets.len() + repl_sym_items.len());
    let mut inserted_replacement = false;
    let mut ensured_next_label = false;

    for (off, item) in sym.items_with_offsets {
        if off == byte_start && matches!(item, SymItem::Label(_)) {
            // Preserve the block-entry label so incoming branches land on replacement start!
            spliced.push(item);
            continue;
        }
        if off >= byte_start && off < byte_end {
            // Preserve any ConstantPool header inside the replaced block so surviving downstream
            // blocks / nested functions keep valid Constant8/Constant16 indices.
            if matches!(item, SymItem::Action(Action::ConstantPool(_))) {
                spliced.push(item);
                continue;
            }
            if !inserted_replacement {
                spliced.extend(repl_sym_items.iter().cloned());
                inserted_replacement = true;
            }
            continue;
        }
        if off == byte_end && !ensured_next_label {
            if !inserted_replacement {
                spliced.extend(repl_sym_items.iter().cloned());
                inserted_replacement = true;
            }
            spliced.push(SymItem::Label(next_lbl));
            ensured_next_label = true;
        }
        spliced.push(item);
    }
    if !inserted_replacement {
        spliced.extend(repl_sym_items);
    }
    if !ensured_next_label {
        spliced.push(SymItem::Label(next_lbl));
    }

    let relaxed = relax_and_encode(spliced)?;
    let act_rep = verify_actions(&relaxed.bytes, swf_version, uri);
    if !act_rep.ok {
        return Err(As2DialectError::VerificationFailed { report: act_rep });
    }

    write_entry_bytes_to_swf(
        &mut working_container,
        &mut working_clusters[cl_idx],
        target,
        relaxed.bytes,
        WritebackOptions {
            deobfuscate: is_cross_tag,
        },
    )?;

    let refreshed_clusters = extract_clusters_from_swf(&mut working_container)?;
    let verify_report = verify_container_and_avm1(&working_container, movie_alias)?;

    *container = working_container;
    *clusters = refreshed_clusters;
    Ok(Avm1PatchOutcome {
        target: target.clone(),
        created_bridge_name: None,
        verify_report,
        detail: format!(
            "replaced AVM1 basic blocks {}..={} in `{target}`",
            start_bid.0, end_bid.0
        ),
    })
}

// ============================================================================
// Internal Helpers
// ============================================================================

fn find_cluster_entry(
    clusters: &[TimelineCodeCluster],
    target: &As2Target,
) -> Result<(usize, ClusterEntry), As2DialectError> {
    for (ci, cl) in clusters.iter().enumerate() {
        for e in &cl.entries {
            if &e.target == target {
                return Ok((ci, e.clone()));
            }
        }
    }
    Err(As2DialectError::Avm1(crate::error::Avm1Error::EntryNotFound(
        target.clone(),
    )))
}

fn verify_container_and_avm1(
    container: &SwfContainer,
    movie_alias: &str,
) -> Result<VerifyReport, As2DialectError> {
    let mut rep = verify_container(container, movie_alias);
    rep.merge(verify_swf_avm1(container, movie_alias));
    if !rep.ok {
        return Err(As2DialectError::VerificationFailed { report: rep });
    }
    Ok(rep)
}

fn timeline_tags_mut(
    container: &mut SwfContainer,
    owner: CharacterId,
) -> Result<&mut Vec<TagSlot>, As2DialectError> {
    if owner.is_stage() {
        Ok(&mut container.tags)
    } else {
        container
            .sprite_mut(owner)
            .map(|sp| &mut sp.sub_tags)
            .ok_or_else(|| As2DialectError::Compile {
                span: None,
                message: format!("DefineSprite({}) not found", owner.0),
            })
    }
}

fn next_slot_id_in(tags: &[TagSlot]) -> TagSlotId {
    let max = tags.iter().map(|t| t.slot_id.0).max().unwrap_or(0);
    TagSlotId(max.saturating_add(1))
}

fn find_nth_show_frame(tags: &[TagSlot], frame_1based: u16) -> Option<usize> {
    let mut seen = 0u16;
    for (idx, t) in tags.iter().enumerate() {
        if t.code == tag_code::SHOW_FRAME {
            seen += 1;
            if seen == frame_1based {
                return Some(idx);
            }
        }
    }
    None
}

fn resolve_cluster_safe_frame_insert_idx(
    tags: &[TagSlot],
    frame_1based: u16,
    placement: Avm1FrameInjectPlacement,
) -> Result<usize, As2DialectError> {
    let show_idx = find_nth_show_frame(tags, frame_1based).ok_or_else(|| {
        As2DialectError::Compile {
            span: None,
            message: format!("ShowFrame #{frame_1based} not found on timeline"),
        }
    })?;
    let frame_start_idx = if frame_1based <= 1 {
        0
    } else {
        find_nth_show_frame(tags, frame_1based - 1).map_or(0, |i| i + 1)
    };
    let clamp_file_attrs = |pos: usize| -> usize {
        if pos == 0 && tags.first().map(|t| t.code) == Some(tag_code::FILE_ATTRIBUTES) {
            1.min(tags.len())
        } else {
            pos
        }
    };

    let mut preferred = match placement {
        Avm1FrameInjectPlacement::Prepend => {
            let first_da = tags[frame_start_idx..show_idx]
                .iter()
                .position(|t| t.code == tag_code::DO_ACTION)
                .map(|rel| frame_start_idx + rel);
            clamp_file_attrs(first_da.unwrap_or(show_idx))
        }
        Avm1FrameInjectPlacement::Append | Avm1FrameInjectPlacement::Replace => show_idx,
    };

    if preferred > 0 && preferred < tags.len() {
        if let (Some(prev_c), Some(curr_c)) = (
            tags[preferred - 1].cluster_id,
            tags[preferred].cluster_id,
        ) {
            if prev_c == curr_c {
                let mut cl_first = preferred - 1;
                while cl_first > 0 && tags[cl_first - 1].cluster_id == Some(curr_c) {
                    cl_first -= 1;
                }
                let mut cl_last = preferred;
                while cl_last + 1 < tags.len() && tags[cl_last + 1].cluster_id == Some(curr_c) {
                    cl_last += 1;
                }
                let can_before = cl_first >= frame_start_idx;
                let can_after = cl_last < show_idx;
                preferred = match placement {
                    Avm1FrameInjectPlacement::Prepend => {
                        if can_before {
                            clamp_file_attrs(cl_first)
                        } else if can_after {
                            cl_last + 1
                        } else {
                            return Err(As2DialectError::Compile {
                                span: None,
                                message: format!(
                                    "frame {frame_1based} is strictly enclosed inside multi-frame Tag-253 cluster {}",
                                    curr_c.0
                                ),
                            });
                        }
                    }
                    Avm1FrameInjectPlacement::Append | Avm1FrameInjectPlacement::Replace => {
                        if can_after {
                            cl_last + 1
                        } else if can_before {
                            clamp_file_attrs(cl_first)
                        } else {
                            return Err(As2DialectError::Compile {
                                span: None,
                                message: format!(
                                    "frame {frame_1based} is strictly enclosed inside multi-frame Tag-253 cluster {}",
                                    curr_c.0
                                ),
                            });
                        }
                    }
                };
            }
        }
    }
    Ok(preferred)
}

fn extract_entry_raw_bytes(
    container: &SwfContainer,
    owner: CharacterId,
    entry: &ClusterEntry,
) -> Result<Vec<u8>, As2DialectError> {
    let tags: &[TagSlot] = if owner.is_stage() {
        &container.tags
    } else {
        container
            .sprite(owner)
            .map(|sp| sp.sub_tags.as_slice())
            .ok_or_else(|| As2DialectError::Compile {
                span: None,
                message: format!("DefineSprite({}) not found", owner.0),
            })?
    };
    let slot = tags
        .iter()
        .find(|t| t.slot_id == entry.owning_slot)
        .ok_or(As2DialectError::Avm1(
            crate::error::Avm1Error::SwfSlotNotFound(entry.owning_slot),
        ))?;
    let raw = container.raw.as_slice();
    let TagPayload::Parsed(ref typed) = slot.payload else {
        return Err(As2DialectError::Compile {
            span: None,
            message: format!("slot {} is opaque", entry.owning_slot),
        });
    };
    let slice = match (&**typed, &entry.kind) {
        (TypedTag::DoAction(s), ClusterEntryKind::DoAction { .. }) => s.as_slice(raw),
        (TypedTag::DoInitAction(i), ClusterEntryKind::DoInitAction { .. }) => i.actions.as_slice(raw),
        (TypedTag::PlaceObject2(p), ClusterEntryKind::ClipAction { record_index, .. }) => p
            .clip_actions
            .as_ref()
            .and_then(|ca| ca.records.get(*record_index))
            .map(|r| r.action_bytes.as_slice(raw))
            .ok_or_else(|| As2DialectError::Compile {
                span: None,
                message: "ClipAction record not found".to_owned(),
            })?,
        (
            TypedTag::PlaceObject3(p)
            | TypedTag::PlaceObject4(afdec_swf::tag::PlaceObject4Tag { base: p, .. }),
            ClusterEntryKind::ClipAction { record_index, .. },
        ) => p
            .clip_actions
            .as_ref()
            .and_then(|ca| ca.records.get(*record_index))
            .map(|r| r.action_bytes.as_slice(raw))
            .ok_or_else(|| As2DialectError::Compile {
                span: None,
                message: "ClipAction record not found".to_owned(),
            })?,
        (TypedTag::DefineButton(b), ClusterEntryKind::ButtonAction { .. }) => b.actions.as_slice(raw),
        (TypedTag::DefineButton2(b), ClusterEntryKind::ButtonAction { cond_index, .. }) => b
            .actions
            .get(*cond_index)
            .map(|c| c.action_bytes.as_slice(raw))
            .ok_or_else(|| As2DialectError::Compile {
                span: None,
                message: "ButtonCondAction not found".to_owned(),
            })?,
        _ => {
            return Err(As2DialectError::Compile {
                span: None,
                message: format!("entry `{}` does not match owning tag code {}", entry.target, slot.code),
            });
        }
    };
    Ok(slice.to_vec())
}

// ============================================================================
// AST Function Wrapping Helpers
// ============================================================================

fn sanitize_as2_ident(name: &str) -> String {
    let s: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if s.is_empty() {
        "fn".to_owned()
    } else {
        s
    }
}

fn allocate_unique_as2_bridge_name(prog: &As2Program, sanitized: &str) -> String {
    let src = crate::printer::print_as2_program(prog);
    for seq in 0u32.. {
        let cand = format!("__afdec_orig_{sanitized}_{seq}");
        if !src.contains(&cand) {
            return cand;
        }
    }
    format!("__afdec_orig_{sanitized}_0")
}

fn wrap_function_in_program(
    prog: &mut As2Program,
    fn_name: &str,
    bridge_name: &str,
    mode: &Avm1WrapMode,
) -> Result<bool, As2DialectError> {
    // Pass 1: Top-level statements (and event handler bodies)
    let mut new_items = Vec::with_capacity(prog.items.len() + 1);
    let mut wrapped = false;

    for item in prog.items.drain(..) {
        match item {
            As2Item::Stmt(stmt) if !wrapped => {
                if let Some(replacement_stmts) =
                    try_wrap_stmt(stmt.clone(), fn_name, bridge_name, mode)?
                {
                    wrapped = true;
                    for s in replacement_stmts {
                        new_items.push(As2Item::Stmt(s));
                    }
                } else {
                    new_items.push(As2Item::Stmt(stmt));
                }
            }
            As2Item::EventHandler(mut ev) if !wrapped => {
                if wrap_in_stmt_vec(&mut ev.body, fn_name, bridge_name, mode)? {
                    wrapped = true;
                }
                new_items.push(As2Item::EventHandler(ev));
            }
            As2Item::Class(mut cls) if !wrapped => {
                let mut new_members = Vec::with_capacity(cls.members.len() + 1);
                for m in cls.members.drain(..) {
                    if !wrapped {
                        if let ClassMember::Method {
                            visibility,
                            is_static,
                            kind,
                            mut decl,
                            span,
                        } = m
                        {
                            let matches_method = decl
                                .name
                                .as_ref()
                                .is_some_and(|n| n.as_str() == fn_name);
                            if matches_method {
                                let orig_params = decl.params.clone();
                                decl.name = Some(Ident::synthetic(bridge_name));
                                let bridge_expr = Expr::Member {
                                    object: Box::new(Expr::This),
                                    property: Ident::synthetic(bridge_name),
                                };
                                let wrapper_decl = build_as2_wrapper_fn(
                                    Some(Ident::synthetic(fn_name)),
                                    &orig_params,
                                    &bridge_expr,
                                    mode,
                                )?;
                                new_members.push(ClassMember::Method {
                                    visibility: crate::ast::MemberVisibility::Private,
                                    is_static,
                                    kind,
                                    decl,
                                    span,
                                });
                                new_members.push(ClassMember::Method {
                                    visibility,
                                    is_static,
                                    kind,
                                    decl: wrapper_decl,
                                    span,
                                });
                                wrapped = true;
                                continue;
                            } else {
                                new_members.push(ClassMember::Method {
                                    visibility,
                                    is_static,
                                    kind,
                                    decl,
                                    span,
                                });
                                continue;
                            }
                        }
                    }
                    new_members.push(m);
                }
                cls.members = new_members;
                new_items.push(As2Item::Class(cls));
            }
            other => new_items.push(other),
        }
    }

    prog.items = new_items;
    Ok(wrapped)
}

fn wrap_in_stmt_vec(
    stmts: &mut Vec<Stmt>,
    fn_name: &str,
    bridge_name: &str,
    mode: &Avm1WrapMode,
) -> Result<bool, As2DialectError> {
    let mut out = Vec::with_capacity(stmts.len() + 1);
    let mut wrapped = false;
    for st in stmts.drain(..) {
        if !wrapped {
            if let Some(repl) = try_wrap_stmt(st.clone(), fn_name, bridge_name, mode)? {
                wrapped = true;
                out.extend(repl);
                continue;
            }
        }
        out.push(st);
    }
    *stmts = out;
    Ok(wrapped)
}

fn try_wrap_stmt(
    stmt: Stmt,
    fn_name: &str,
    bridge_name: &str,
    mode: &Avm1WrapMode,
) -> Result<Option<Vec<Stmt>>, As2DialectError> {
    match stmt {
        Stmt::Function(mut orig_fn) => {
            if orig_fn.name.as_ref().is_some_and(|n| n.as_str() == fn_name) {
                let orig_params = orig_fn.params.clone();
                orig_fn.name = Some(Ident::synthetic(bridge_name));
                let bridge_expr = Expr::Ident(Ident::synthetic(bridge_name));
                let wrapper_fn = build_as2_wrapper_fn(
                    Some(Ident::synthetic(fn_name)),
                    &orig_params,
                    &bridge_expr,
                    mode,
                )?;
                return Ok(Some(vec![
                    Stmt::Function(orig_fn),
                    Stmt::Function(wrapper_fn),
                ]));
            }
        }
        Stmt::Expr(Expr::Assign {
            op: AssignOp::Assign,
            lhs,
            rhs,
        }) => {
            if let Expr::Function(orig_fn) = *rhs {
                let lhs_str = print_as2_expr(&lhs);
                let trailing_match = match lhs.as_ref() {
                    Expr::Ident(id) => id.as_str() == fn_name,
                    Expr::Member { property, .. } => property.as_str() == fn_name,
                    _ => false,
                };
                if lhs_str == fn_name || trailing_match {
                    let orig_params = orig_fn.params.clone();
                    // Store original function on the same owner object (or variable) under `bridge_name`.
                    let bridge_lhs = match lhs.as_ref() {
                        Expr::Member { object, .. } => Expr::Member {
                            object: object.clone(),
                            property: Ident::synthetic(bridge_name),
                        },
                        _ => Expr::Ident(Ident::synthetic(bridge_name)),
                    };
                    let wrapper_fn =
                        build_as2_wrapper_fn(None, &orig_params, &bridge_lhs, mode)?;
                    return Ok(Some(vec![
                        Stmt::Expr(Expr::Assign {
                            op: AssignOp::Assign,
                            lhs: Box::new(bridge_lhs),
                            rhs: Box::new(Expr::Function(orig_fn)),
                        }),
                        Stmt::Expr(Expr::Assign {
                            op: AssignOp::Assign,
                            lhs,
                            rhs: Box::new(Expr::Function(Box::new(wrapper_fn))),
                        }),
                    ]));
                }
            }
        }
        Stmt::Var(mut decls) => {
            if let Some(pos) = decls.iter().position(|d| {
                d.name.as_str() == fn_name && matches!(d.init, Some(Expr::Function(_)))
            }) {
                if let Some(Expr::Function(orig_fn)) = decls[pos].init.take() {
                    let orig_params = orig_fn.params.clone();
                    let bridge_expr = Expr::Ident(Ident::synthetic(bridge_name));
                    let wrapper_fn =
                        build_as2_wrapper_fn(None, &orig_params, &bridge_expr, mode)?;
                    decls[pos].init = Some(Expr::Function(Box::new(wrapper_fn)));
                    let bridge_decl = Stmt::Var(vec![VarDeclarator {
                        reg: None,
                        name: Ident::synthetic(bridge_name),
                        ty: None,
                        init: Some(Expr::Function(orig_fn)),
                    }]);
                    return Ok(Some(vec![bridge_decl, Stmt::Var(decls)]));
                }
            }
        }
        _ => {}
    }
    Ok(None)
}

fn build_as2_wrapper_fn(
    name: Option<Ident>,
    orig_params: &[ParamDecl],
    bridge_expr: &Expr,
    mode: &Avm1WrapMode,
) -> Result<FnDecl, As2DialectError> {
    // Strip any `@reg(n)` bindings from wrapper params so normal `arguments` forwarding works cleanly.
    let params: Vec<ParamDecl> = orig_params
        .iter()
        .map(|p| ParamDecl {
            reg: None,
            name: p.name.clone(),
            ty: p.ty.clone(),
        })
        .collect();

    // `<bridge_expr>.apply(this, arguments)` forwards exact `this` + all variadic `arguments`!
    let forward_call = Expr::Call {
        callee: Box::new(Expr::Member {
            object: Box::new(bridge_expr.clone()),
            property: Ident::synthetic("apply"),
        }),
        args: vec![Expr::This, Expr::Ident(Ident::synthetic("arguments"))],
    };

    let body: Vec<Stmt> = match mode {
        Avm1WrapMode::Before { before_stmts } => {
            let mut stmts = parse_as2_stmts(before_stmts)?;
            stmts.push(Stmt::Return(Some(forward_call)));
            stmts
        }
        Avm1WrapMode::After {
            result_var,
            after_stmts,
        } => {
            let rname = result_var.as_deref().unwrap_or("__ret");
            let mut stmts = vec![Stmt::Var(vec![VarDeclarator {
                reg: None,
                name: Ident::synthetic(rname),
                ty: None,
                init: Some(forward_call),
            }])];
            stmts.extend(parse_as2_stmts(after_stmts)?);
            stmts.push(Stmt::Return(Some(Expr::Ident(Ident::synthetic(rname)))));
            stmts
        }
        Avm1WrapMode::Around {
            orig_alias,
            wrapper_body,
        } => {
            let alias = orig_alias.as_deref().unwrap_or("__orig");
            let mut stmts = parse_as2_stmts(wrapper_body)?;
            rewrite_as2_orig_alias_in_stmts(&mut stmts, alias, bridge_expr);
            // Also bind `var __orig = <bridge_expr>;` in case alias is referenced as a value.
            let mut out = vec![Stmt::Var(vec![VarDeclarator {
                reg: None,
                name: Ident::synthetic(alias),
                ty: None,
                init: Some(bridge_expr.clone()),
            }])];
            out.extend(stmts);
            out
        }
    };

    Ok(FnDecl {
        name,
        params,
        return_type: None,
        fn2: None,
        body,
        span: SourceSpan::default(),
    })
}

fn rewrite_as2_orig_alias_in_stmts(stmts: &mut [Stmt], alias: &str, bridge_expr: &Expr) {
    for st in stmts {
        match st {
            Stmt::Block(v) => rewrite_as2_orig_alias_in_stmts(v, alias, bridge_expr),
            Stmt::Var(decls) => {
                for d in decls {
                    if let Some(ref mut e) = d.init {
                        rewrite_as2_orig_alias_in_expr(e, alias, bridge_expr);
                    }
                }
            }
            Stmt::Expr(e) | Stmt::Throw(e) => rewrite_as2_orig_alias_in_expr(e, alias, bridge_expr),
            Stmt::Return(Some(e)) => rewrite_as2_orig_alias_in_expr(e, alias, bridge_expr),
            Stmt::If {
                cond,
                then_branch,
                else_branch,
            } => {
                rewrite_as2_orig_alias_in_expr(cond, alias, bridge_expr);
                rewrite_as2_orig_alias_in_stmts(std::slice::from_mut(then_branch), alias, bridge_expr);
                if let Some(eb) = else_branch {
                    rewrite_as2_orig_alias_in_stmts(std::slice::from_mut(eb), alias, bridge_expr);
                }
            }
            Stmt::While { cond, body } | Stmt::DoWhile { body, cond } => {
                rewrite_as2_orig_alias_in_expr(cond, alias, bridge_expr);
                rewrite_as2_orig_alias_in_stmts(std::slice::from_mut(body), alias, bridge_expr);
            }
            Stmt::For {
                init,
                cond,
                update,
                body,
            } => {
                if let Some(fi) = init {
                    match fi {
                        crate::ast::ForInit::Var(ds) => {
                            for d in ds {
                                if let Some(ref mut e) = d.init {
                                    rewrite_as2_orig_alias_in_expr(e, alias, bridge_expr);
                                }
                            }
                        }
                        crate::ast::ForInit::Expr(e) => {
                            rewrite_as2_orig_alias_in_expr(e, alias, bridge_expr);
                        }
                    }
                }
                if let Some(c) = cond {
                    rewrite_as2_orig_alias_in_expr(c, alias, bridge_expr);
                }
                if let Some(u) = update {
                    rewrite_as2_orig_alias_in_expr(u, alias, bridge_expr);
                }
                rewrite_as2_orig_alias_in_stmts(std::slice::from_mut(body), alias, bridge_expr);
            }
            Stmt::ForIn {
                binding,
                object,
                body,
            } => {
                if let crate::ast::ForInBinding::Target(e) = binding {
                    rewrite_as2_orig_alias_in_expr(e, alias, bridge_expr);
                }
                rewrite_as2_orig_alias_in_expr(object, alias, bridge_expr);
                rewrite_as2_orig_alias_in_stmts(std::slice::from_mut(body), alias, bridge_expr);
            }
            Stmt::Switch {
                discriminant,
                cases,
            } => {
                rewrite_as2_orig_alias_in_expr(discriminant, alias, bridge_expr);
                for c in cases {
                    if let Some(ref mut t) = c.test {
                        rewrite_as2_orig_alias_in_expr(t, alias, bridge_expr);
                    }
                    rewrite_as2_orig_alias_in_stmts(&mut c.body, alias, bridge_expr);
                }
            }
            Stmt::Try {
                try_body,
                catch_clause,
                finally_body,
            } => {
                rewrite_as2_orig_alias_in_stmts(try_body, alias, bridge_expr);
                if let Some(cc) = catch_clause {
                    rewrite_as2_orig_alias_in_stmts(&mut cc.body, alias, bridge_expr);
                }
                if let Some(fb) = finally_body {
                    rewrite_as2_orig_alias_in_stmts(fb, alias, bridge_expr);
                }
            }
            Stmt::With { object, body }
            | Stmt::TellTarget {
                target: object,
                body,
            }
            | Stmt::IfFrameLoaded {
                frame: object,
                body,
            } => {
                rewrite_as2_orig_alias_in_expr(object, alias, bridge_expr);
                rewrite_as2_orig_alias_in_stmts(body, alias, bridge_expr);
            }
            Stmt::Labeled { stmt, .. } => {
                rewrite_as2_orig_alias_in_stmts(std::slice::from_mut(stmt), alias, bridge_expr);
            }
            _ => {}
        }
    }
}

fn rewrite_as2_orig_alias_in_expr(expr: &mut Expr, alias: &str, bridge_expr: &Expr) {
    match expr {
        Expr::Call { callee, args } => {
            for a in args.iter_mut() {
                rewrite_as2_orig_alias_in_expr(a, alias, bridge_expr);
            }
            if matches!(callee.as_ref(), Expr::Ident(id) if id.as_str() == alias) {
                // Rewrite `__orig(a, b)` -> `<bridge_expr>.call(this, a, b)` so `this` is preserved!
                let mut call_args = Vec::with_capacity(args.len() + 1);
                call_args.push(Expr::This);
                call_args.append(args);
                **callee = Expr::Member {
                    object: Box::new(bridge_expr.clone()),
                    property: Ident::synthetic("call"),
                };
                *args = call_args;
            } else {
                rewrite_as2_orig_alias_in_expr(callee, alias, bridge_expr);
            }
        }
        Expr::Binary { lhs, rhs, .. } | Expr::Assign { lhs, rhs, .. } => {
            rewrite_as2_orig_alias_in_expr(lhs, alias, bridge_expr);
            rewrite_as2_orig_alias_in_expr(rhs, alias, bridge_expr);
        }
        Expr::Unary { expr: e, .. } | Expr::Update { target: e, .. } => {
            rewrite_as2_orig_alias_in_expr(e, alias, bridge_expr);
        }
        Expr::Member { object, .. } => rewrite_as2_orig_alias_in_expr(object, alias, bridge_expr),
        Expr::Index { object, index } => {
            rewrite_as2_orig_alias_in_expr(object, alias, bridge_expr);
            rewrite_as2_orig_alias_in_expr(index, alias, bridge_expr);
        }
        Expr::Conditional {
            cond,
            then_expr,
            else_expr,
        } => {
            rewrite_as2_orig_alias_in_expr(cond, alias, bridge_expr);
            rewrite_as2_orig_alias_in_expr(then_expr, alias, bridge_expr);
            rewrite_as2_orig_alias_in_expr(else_expr, alias, bridge_expr);
        }
        Expr::New { callee, args } => {
            rewrite_as2_orig_alias_in_expr(callee, alias, bridge_expr);
            for a in args {
                rewrite_as2_orig_alias_in_expr(a, alias, bridge_expr);
            }
        }
        Expr::Array(es) | Expr::Seq(es) => {
            for e in es {
                rewrite_as2_orig_alias_in_expr(e, alias, bridge_expr);
            }
        }
        Expr::Object(ps) => {
            for (_, v) in ps {
                rewrite_as2_orig_alias_in_expr(v, alias, bridge_expr);
            }
        }
        _ => {}
    }
}

// ============================================================================
// Structured Symbolic Decoder & Constant/Stack Helpers
// ============================================================================

struct DecodedSymStream {
    items_with_offsets: Vec<(u32, SymItem)>,
    offset_to_label: FxHashMap<u32, u32>,
    next_label: u32,
    next_block_id: u32,
}

/// Decodes a clean AVM1 action buffer into a relocatable `SymItem` stream preserving ALL
/// `Jump`/`If` targets AND nested `DefineFunction`/`DefineFunction2`/`With`/`Try` `BlockMark`s.
fn decode_bytes_to_sym_items(bytes: &[u8]) -> Result<DecodedSymStream, As2DialectError> {
    let mut instrs = Vec::new();
    let mut pos = 0usize;
    while pos < bytes.len() {
        let dec = decode_action_at(bytes, pos, bytes.len(), 0)?;
        pos += dec.byte_len as usize;
        instrs.push(dec);
    }

    // 1. Collect all branch targets and nested block end offsets.
    let mut needed_labels: FxHashSet<u32> = FxHashSet::default();
    let mut block_marks_at: FxHashMap<u32, Vec<(u32, BlockPart)>> = FxHashMap::default();
    let mut header_block_ids: FxHashMap<u32, u32> = FxHashMap::default();
    let mut next_block_id = 1u32;

    for dec in &instrs {
        // Pre-bind every instruction start offset so `@bb<k>` can reference any block cleanly.
        needed_labels.insert(dec.offset);
        let epc = dec.end_offset();
        match &dec.action {
            Action::Jump(off) | Action::If(off) => {
                let tgt = (i64::from(epc) + i64::from(*off)) as u32;
                needed_labels.insert(tgt);
            }
            Action::DefineFunction { code_size, .. } => {
                let bid = next_block_id;
                next_block_id += 1;
                header_block_ids.insert(dec.offset, bid);
                let end_off = epc.saturating_add(u32::from(*code_size));
                block_marks_at
                    .entry(end_off)
                    .or_default()
                    .push((bid, BlockPart::BodyEnd));
            }
            Action::DefineFunction2(h) => {
                let bid = next_block_id;
                next_block_id += 1;
                header_block_ids.insert(dec.offset, bid);
                let end_off = epc.saturating_add(u32::from(h.code_size));
                block_marks_at
                    .entry(end_off)
                    .or_default()
                    .push((bid, BlockPart::BodyEnd));
            }
            Action::With { size } => {
                let bid = next_block_id;
                next_block_id += 1;
                header_block_ids.insert(dec.offset, bid);
                let end_off = epc.saturating_add(u32::from(*size));
                block_marks_at
                    .entry(end_off)
                    .or_default()
                    .push((bid, BlockPart::BodyEnd));
            }
            Action::Try(h) => {
                let bid = next_block_id;
                next_block_id += 1;
                header_block_ids.insert(dec.offset, bid);
                let try_end = epc.saturating_add(u32::from(h.try_size));
                let catch_end = if h.has_catch {
                    try_end.saturating_add(u32::from(h.catch_size))
                } else {
                    try_end
                };
                let fin_end = if h.has_finally {
                    catch_end.saturating_add(u32::from(h.finally_size))
                } else {
                    catch_end
                };
                block_marks_at
                    .entry(try_end)
                    .or_default()
                    .push((bid, BlockPart::TryEnd));
                if h.has_catch {
                    block_marks_at
                        .entry(catch_end)
                        .or_default()
                        .push((bid, BlockPart::CatchEnd));
                }
                block_marks_at
                    .entry(fin_end)
                    .or_default()
                    .push((bid, BlockPart::BodyEnd));
            }
            _ => {}
        }
    }
    needed_labels.insert(bytes.len() as u32);

    let mut sorted_offs: Vec<u32> = needed_labels.into_iter().collect();
    sorted_offs.sort_unstable();
    let mut offset_to_label: FxHashMap<u32, u32> = FxHashMap::default();
    let mut next_label = 1u32;
    for off in sorted_offs {
        offset_to_label.insert(off, next_label);
        next_label += 1;
    }

    // 2. Emit symbolic stream with boundary marks and labels at exact offsets.
    let mut items_with_offsets = Vec::with_capacity(instrs.len() * 2 + 4);
    for dec in &instrs {
        if let Some(marks) = block_marks_at.remove(&dec.offset) {
            for (bid, part) in marks {
                items_with_offsets.push((dec.offset, SymItem::BlockMark { id: bid, part }));
            }
        }
        if let Some(&lbl) = offset_to_label.get(&dec.offset) {
            items_with_offsets.push((dec.offset, SymItem::Label(lbl)));
        }
        let epc = dec.end_offset();
        let sym = match &dec.action {
            Action::Jump(off) => {
                let tgt = (i64::from(epc) + i64::from(*off)) as u32;
                let lbl = offset_to_label.get(&tgt).copied().ok_or_else(|| {
                    As2DialectError::Compile {
                        span: None,
                        message: format!("unaligned jump target {tgt} at offset {}", dec.offset),
                    }
                })?;
                SymItem::Jump(lbl)
            }
            Action::If(off) => {
                let tgt = (i64::from(epc) + i64::from(*off)) as u32;
                let lbl = offset_to_label.get(&tgt).copied().ok_or_else(|| {
                    As2DialectError::Compile {
                        span: None,
                        message: format!("unaligned branch target {tgt} at offset {}", dec.offset),
                    }
                })?;
                SymItem::JumpIf(lbl)
            }
            Action::DefineFunction { name, params, .. } => SymItem::BlockHeader {
                id: header_block_ids[&dec.offset],
                kind: BlockHeaderKind::DefineFunction {
                    name: name.clone(),
                    params: params.clone(),
                },
            },
            Action::DefineFunction2(h) => SymItem::BlockHeader {
                id: header_block_ids[&dec.offset],
                kind: BlockHeaderKind::DefineFunction2(h.clone()),
            },
            Action::With { .. } => SymItem::BlockHeader {
                id: header_block_ids[&dec.offset],
                kind: BlockHeaderKind::With,
            },
            Action::Try(h) => SymItem::BlockHeader {
                id: header_block_ids[&dec.offset],
                kind: BlockHeaderKind::Try(h.clone()),
            },
            other => SymItem::Action(other.clone()),
        };
        items_with_offsets.push((dec.offset, sym));
    }

    let end_off = bytes.len() as u32;
    if let Some(marks) = block_marks_at.remove(&end_off) {
        for (bid, part) in marks {
            items_with_offsets.push((end_off, SymItem::BlockMark { id: bid, part }));
        }
    }
    if let Some(&lbl) = offset_to_label.get(&end_off) {
        items_with_offsets.push((end_off, SymItem::Label(lbl)));
    }

    Ok(DecodedSymStream {
        items_with_offsets,
        offset_to_label,
        next_label,
        next_block_id,
    })
}

fn resolve_push_value(pv: &PushValue, cpool: &[Avm1String]) -> Option<Avm1ConstantValue> {
    match pv {
        PushValue::Int(v) => Some(Avm1ConstantValue::Int(*v)),
        PushValue::Float(bits) => Some(Avm1ConstantValue::Number(f64::from(f32::from_bits(*bits)))),
        PushValue::Double(bits) => Some(Avm1ConstantValue::Number(f64::from_bits(*bits))),
        PushValue::Boolean(b) => Some(Avm1ConstantValue::Bool(*b)),
        PushValue::String(s) => Some(Avm1ConstantValue::String(s.as_str().to_owned())),
        PushValue::Constant8(i) => cpool
            .get(usize::from(*i))
            .map(|s| Avm1ConstantValue::String(s.as_str().to_owned())),
        PushValue::Constant16(i) => cpool
            .get(usize::from(*i))
            .map(|s| Avm1ConstantValue::String(s.as_str().to_owned())),
        _ => None,
    }
}

fn avm1_const_matches(found: &Avm1ConstantValue, expected: &Avm1ConstantValue) -> bool {
    match (found, expected) {
        (Avm1ConstantValue::Int(a), Avm1ConstantValue::Int(b)) => a == b,
        (Avm1ConstantValue::Number(a), Avm1ConstantValue::Number(b)) => (a - b).abs() <= 1e-9,
        (Avm1ConstantValue::Int(a), Avm1ConstantValue::Number(b)) => {
            (f64::from(*a) - b).abs() <= 1e-9
        }
        (Avm1ConstantValue::Number(a), Avm1ConstantValue::Int(b)) => {
            (a - f64::from(*b)).abs() <= 1e-9
        }
        (Avm1ConstantValue::String(a), Avm1ConstantValue::String(b)) => a == b,
        (Avm1ConstantValue::Bool(a), Avm1ConstantValue::Bool(b)) => a == b,
        _ => false,
    }
}

fn build_avm1_push_value(val: &Avm1ConstantValue, active_cpool: &[Avm1String]) -> PushValue {
    match val {
        Avm1ConstantValue::Int(v) => PushValue::Int(*v),
        Avm1ConstantValue::Number(v) => PushValue::from_f64(*v),
        Avm1ConstantValue::Bool(b) => PushValue::Boolean(*b),
        Avm1ConstantValue::String(s) => {
            if let Some(pos) = active_cpool.iter().position(|e| e.as_str() == s) {
                if let Ok(idx8) = u8::try_from(pos) {
                    return PushValue::Constant8(idx8);
                }
                if let Ok(idx16) = u16::try_from(pos) {
                    return PushValue::Constant16(idx16);
                }
            }
            PushValue::String(Avm1String::from_utf8(s))
        }
    }
}

/// Computes static net stack delta of a straight-line instruction sequence if statically determinable.
/// Returns `None` for terminal blocks (`Return`/`Throw`/`End`) or dynamic call arg counts.
fn compute_action_stack_delta(action: &Action) -> Option<i32> {
    match action {
        Action::Push(vals) => Some(vals.len() as i32),
        Action::Pop | Action::Trace | Action::If(_) | Action::GotoFrame2 { .. } => Some(-1),
        Action::PushDuplicate | Action::GetTime => Some(1),
        Action::StackSwap
        | Action::Not
        | Action::ToInteger
        | Action::ToNumber
        | Action::ToString
        | Action::TypeOf
        | Action::TargetPath
        | Action::Increment
        | Action::Decrement
        | Action::StringLength
        | Action::MbStringLength
        | Action::CharToAscii
        | Action::AsciiToChar
        | Action::MbCharToAscii
        | Action::MbAsciiToChar
        | Action::RandomNumber
        | Action::GetVariable
        | Action::Delete2
        | Action::StoreRegister(_)
        | Action::ConstantPool(_)
        | Action::StrictMode(_)
        | Action::Play
        | Action::Stop
        | Action::NextFrame
        | Action::PrevFrame
        | Action::ToggleQuality
        | Action::StopSounds
        | Action::EndDrag
        | Action::GotoFrame(_)
        | Action::GotoLabel(_)
        | Action::GetUrl { .. }
        | Action::SetTarget(_)
        | Action::Jump(_) => Some(0),
        Action::Add
        | Action::Add2
        | Action::StringAdd
        | Action::Subtract
        | Action::Multiply
        | Action::Divide
        | Action::Modulo
        | Action::Equals
        | Action::Equals2
        | Action::StrictEquals
        | Action::Less
        | Action::Less2
        | Action::Greater
        | Action::StringEquals
        | Action::StringLess
        | Action::StringGreater
        | Action::And
        | Action::Or
        | Action::BitAnd
        | Action::BitOr
        | Action::BitXor
        | Action::BitLShift
        | Action::BitRShift
        | Action::BitURShift
        | Action::InstanceOf
        | Action::CastOp
        | Action::GetMember
        | Action::GetProperty
        | Action::Delete => Some(-1),
        Action::SetVariable | Action::DefineLocal | Action::GetUrl2(_) | Action::Extends => Some(-2),
        Action::DefineLocal2 | Action::SetTarget2 | Action::RemoveSprite | Action::Call => Some(-1),
        Action::SetMember | Action::SetProperty | Action::CloneSprite => Some(-3),
        Action::StringExtract | Action::MbStringExtract => Some(-2),
        Action::Return | Action::Throw | Action::End => None,
        _ => None,
    }
}

fn compute_cfg_range_stack_delta(cfg: &Avm1Cfg, start: u32, end: u32) -> Option<i32> {
    let mut delta = 0i32;
    for (&pc, dec) in cfg.instructions.range(start..end) {
        let _ = pc;
        delta += compute_action_stack_delta(&dec.action)?;
    }
    Some(delta)
}

fn compute_sym_items_stack_delta(items: &[SymItem]) -> Option<i32> {
    let mut delta = 0i32;
    for it in items {
        match it {
            SymItem::Label(_) | SymItem::Jump(_) => {}
            SymItem::JumpIf(_) => delta -= 1,
            SymItem::Action(a) => delta += compute_action_stack_delta(a)?,
            SymItem::BlockHeader { .. } | SymItem::BlockMark { .. } => return None,
        }
    }
    Some(delta)
}

/// Surgically replaces constant operand(s) inside a cross-tag AVM1 cluster (e.g. `[DoAction, Tag 253]`)
/// directly on CFG-verified reachable `Action::Push` instructions, preserving opaque tag prefixes
/// and `UnreachableJunkSpan`s while relocating every intra-cluster `ActionJump`/`ActionIf` `i16`
/// offset and nested block header size across `2B <-> 6B` `RecordHeader` boundaries.
fn patch_constant_in_cross_tag_cluster(
    container: &mut SwfContainer,
    cluster: &TimelineCodeCluster,
    entry: &ClusterEntry,
    selector: &Avm1ConstantSelector,
    new_val: &Avm1ConstantValue,
) -> Result<usize, As2DialectError> {
    let cfg = cluster.cfg.as_ref().ok_or_else(|| As2DialectError::Compile {
        span: None,
        message: "cross-tag cluster has no decoded CFG".to_owned(),
    })?;
    let owner = cluster.timeline_owner;
    let member_set: FxHashSet<TagSlotId> = cluster.member_slots.iter().copied().collect();

    let view = {
        let tags = if owner.is_stage() {
            container.tags.as_slice()
        } else {
            container
                .sprite(owner)
                .map(|s| s.sub_tags.as_slice())
                .ok_or_else(|| As2DialectError::Compile {
                    span: None,
                    message: format!("DefineSprite({}) not found", owner.0),
                })?
        };
        TimelineVirtualView::from_timeline(container, owner, tags)?
    };

    // 1. Scan reachable `Action::Push` instructions across the entire cross-tag CFG.
    struct PushPatchSite {
        voff: u32,
        old_len: usize,
        new_bytes: Vec<u8>,
    }
    let mut active_cpool: Vec<Avm1String> = Vec::new();
    let mut sites: Vec<PushPatchSite> = Vec::new();
    let mut replaced_count = 0usize;
    let mut matched_idx = 0usize;

    for (&voff, dec) in &cfg.instructions {
        match &dec.action {
            Action::ConstantPool(pool) => {
                active_cpool = pool.clone();
            }
            Action::Push(vals) => {
                let mut updated = vals.clone();
                let mut touched = false;
                match selector {
                    Avm1ConstantSelector::BytecodeOffset {
                        offset,
                        push_item_index,
                    } => {
                        let rel_match = voff >= entry.declared_span.start
                            && voff < entry.declared_span.end
                            && (voff - entry.declared_span.start) == *offset;
                        if voff == *offset || rel_match {
                            let idx = push_item_index.unwrap_or(0);
                            let vlen = updated.len();
                            let slot =
                                updated.get_mut(idx).ok_or_else(|| As2DialectError::Compile {
                                    span: None,
                                    message: format!(
                                        "push_item_index {idx} out of bounds at offset {offset} (len={vlen})"
                                    ),
                                })?;
                            *slot = build_avm1_push_value(new_val, &active_cpool);
                            replaced_count += 1;
                            touched = true;
                        }
                    }
                    Avm1ConstantSelector::MatchValue {
                        expected,
                        occurrence,
                    } => {
                        for pv in updated.iter_mut() {
                            if let Some(found) = resolve_push_value(pv, &active_cpool) {
                                if avm1_const_matches(&found, expected) {
                                    if occurrence.map_or(true, |want| want == matched_idx) {
                                        *pv = build_avm1_push_value(new_val, &active_cpool);
                                        replaced_count += 1;
                                        touched = true;
                                    }
                                    matched_idx += 1;
                                }
                            }
                        }
                    }
                }
                if touched {
                    let mut new_bytes = Vec::new();
                    encode_action(&Action::Push(updated), &mut new_bytes)?;
                    sites.push(PushPatchSite {
                        voff,
                        old_len: dec.byte_len as usize,
                        new_bytes,
                    });
                }
            }
            _ => {}
        }
    }

    if replaced_count == 0 {
        return Err(As2DialectError::Compile {
            span: None,
            message: format!(
                "no matching AVM1 constant found for selector {selector:?} in cross-tag `{}`",
                entry.target
            ),
        });
    }

    // 2. Collect ordered timeline slots spanning from first to last cluster member.
    let first_ti = view
        .tag_spans
        .iter()
        .position(|ts| member_set.contains(&ts.slot_id))
        .ok_or_else(|| As2DialectError::Compile {
            span: None,
            message: "cluster slots not found in TimelineVirtualView".to_owned(),
        })?;
    let last_ti = view
        .tag_spans
        .iter()
        .rposition(|ts| member_set.contains(&ts.slot_id))
        .unwrap_or(first_ti);

    struct SlotWork {
        slot_id: TagSlotId,
        header_enc: afdec_swf::HeaderEncoding,
        old_body_start: u32,
        old_body_end: u32,
        new_body_start: i64,
        body: Vec<u8>,
        sites_in_slot: Vec<(usize, usize, Vec<u8>)>, // (old_rel_start, old_len, new_bytes)
        modified: bool,
    }

    let raw_arc = container.raw.clone();
    let raw = raw_arc.as_slice();
    let mut slot_works: Vec<SlotWork> = Vec::with_capacity(last_ti - first_ti + 1);
    {
        let tags = if owner.is_stage() {
            container.tags.as_slice()
        } else {
            &container.sprite(owner).unwrap().sub_tags
        };
        for ts in &view.tag_spans[first_ti..=last_ti] {
            let slot = tags
                .iter()
                .find(|t| t.slot_id == ts.slot_id)
                .ok_or(crate::error::Avm1Error::SwfSlotNotFound(ts.slot_id))?;
            let mut body = Vec::new();
            if let Some(orig) = slot.origin {
                if !slot.needs_reencode() {
                    body.extend_from_slice(orig.body_span.slice(raw));
                }
            }
            if body.is_empty() {
                match &slot.payload {
                    TagPayload::Opaque { span, owned, .. } => {
                        body.extend_from_slice(owned.as_deref().unwrap_or_else(|| span.slice(raw)));
                    }
                    TagPayload::Parsed(typed) => {
                        afdec_swf::tag::encode::encode_typed_tag_body(
                            typed,
                            raw,
                            container.header.version,
                            &mut body,
                        )
                        .map_err(crate::error::Avm1Error::from)?;
                    }
                }
            }
            slot_works.push(SlotWork {
                slot_id: ts.slot_id,
                header_enc: slot.header_encoding,
                old_body_start: ts.body_span.start,
                old_body_end: ts.body_span.end,
                new_body_start: i64::from(ts.body_span.start),
                body,
                sites_in_slot: Vec::new(),
                modified: false,
            });
        }
    }

    // Assign each PatchSite to its owning slot.
    for site in sites {
        let Some(sw) = slot_works
            .iter_mut()
            .find(|s| site.voff >= s.old_body_start && site.voff < s.old_body_end)
        else {
            return Err(As2DialectError::Compile {
                span: None,
                message: format!(
                    "patched constant at virtual offset {} does not map to any cluster slot",
                    site.voff
                ),
            });
        };
        let rel = (site.voff - sw.old_body_start) as usize;
        sw.sites_in_slot.push((rel, site.old_len, site.new_bytes));
        sw.modified = true;
    }

    // Splice new Push bytes inside each modified slot (descending order preserves earlier offsets).
    for sw in &mut slot_works {
        if sw.sites_in_slot.is_empty() {
            continue;
        }
        sw.sites_in_slot.sort_by_key(|(rel, _, _)| *rel);
        for &(rel, old_len, ref new_bytes) in sw.sites_in_slot.iter().rev() {
            if rel + old_len > sw.body.len() {
                return Err(As2DialectError::Compile {
                    span: None,
                    message: format!(
                        "constant splice [{rel}..{}) exceeds slot {} body length {}",
                        rel + old_len,
                        sw.slot_id,
                        sw.body.len()
                    ),
                });
            }
            sw.body.splice(rel..rel + old_len, new_bytes.iter().copied());
        }
    }

    // Compute exact post-edit virtual body_start for every slot (accounting for 2B <-> 6B RecordHeaders).
    let mut cursor = i64::from(view.tag_spans[first_ti].header_span.start);
    for sw in &mut slot_works {
        let hdr_len: i64 =
            if sw.header_enc == afdec_swf::HeaderEncoding::Short && sw.body.len() < 63 {
                2
            } else {
                6
            };
        cursor += hdr_len;
        sw.new_body_start = cursor;
        cursor += sw.body.len() as i64;
    }

    let map_old_voff = |old_voff: u32| -> Option<(usize, usize, i64)> {
        for (si, sw) in slot_works.iter().enumerate() {
            if old_voff >= sw.old_body_start && old_voff <= sw.old_body_end {
                let old_rel = (old_voff - sw.old_body_start) as usize;
                let mut new_rel = old_rel as i64;
                for &(s_rel, s_old_len, ref s_new) in &sw.sites_in_slot {
                    if s_rel < old_rel {
                        new_rel += s_new.len() as i64 - s_old_len as i64;
                    }
                }
                return Some((si, new_rel as usize, sw.new_body_start + new_rel));
            }
        }
        None
    };

    // 3. Relocate every enclosing block size (`DefineFunction*`, `With`, `Try`) and every `Jump`/`If`!
    struct BytePatch {
        slot_idx: usize,
        rel_off: usize,
        bytes: [u8; 2],
    }
    let mut byte_patches: Vec<BytePatch> = Vec::new();

    for (&voff, dec) in &cfg.instructions {
        let epc = dec.end_offset();
        match &dec.action {
            Action::Jump(off) | Action::If(off) => {
                if cfg.invalid_targets.contains_key(&voff) {
                    continue;
                }
                let raw_tgt = i64::from(epc) + i64::from(*off);
                if raw_tgt < 0 || raw_tgt > i64::from(u32::MAX) {
                    continue;
                }
                let Some((si, new_epc_rel, new_epc_voff)) = map_old_voff(epc) else {
                    continue;
                };
                let Some((_, _, new_tgt_voff)) = map_old_voff(raw_tgt as u32) else {
                    continue;
                };
                let new_delta = new_tgt_voff - new_epc_voff;
                if new_delta != i64::from(*off) {
                    let new_i16 = i16::try_from(new_delta)
                        .map_err(|_| crate::error::Avm1Error::BranchOffsetOverflow(new_delta))?;
                    byte_patches.push(BytePatch {
                        slot_idx: si,
                        rel_off: new_epc_rel - 2,
                        bytes: new_i16.to_le_bytes(),
                    });
                }
            }
            Action::DefineFunction { code_size, .. } => {
                let old_end = epc.saturating_add(u32::from(*code_size));
                if let (Some((si, new_epc_rel, new_start)), Some((_, _, new_end))) =
                    (map_old_voff(epc), map_old_voff(old_end))
                {
                    let new_sz = new_end - new_start;
                    if new_sz != i64::from(*code_size) {
                        let sz16 = u16::try_from(new_sz).map_err(|_| As2DialectError::Compile {
                            span: None,
                            message: format!("DefineFunction body overflow ({new_sz} > 65535)"),
                        })?;
                        byte_patches.push(BytePatch {
                            slot_idx: si,
                            rel_off: new_epc_rel - 2,
                            bytes: sz16.to_le_bytes(),
                        });
                    }
                }
            }
            Action::DefineFunction2(h) => {
                let old_end = epc.saturating_add(u32::from(h.code_size));
                if let (Some((si, new_epc_rel, new_start)), Some((_, _, new_end))) =
                    (map_old_voff(epc), map_old_voff(old_end))
                {
                    let new_sz = new_end - new_start;
                    if new_sz != i64::from(h.code_size) {
                        let sz16 = u16::try_from(new_sz).map_err(|_| As2DialectError::Compile {
                            span: None,
                            message: format!("DefineFunction2 body overflow ({new_sz} > 65535)"),
                        })?;
                        byte_patches.push(BytePatch {
                            slot_idx: si,
                            rel_off: new_epc_rel - 2,
                            bytes: sz16.to_le_bytes(),
                        });
                    }
                }
            }
            Action::With { size } => {
                let old_end = epc.saturating_add(u32::from(*size));
                if let (Some((si, new_epc_rel, new_start)), Some((_, _, new_end))) =
                    (map_old_voff(epc), map_old_voff(old_end))
                {
                    let new_sz = new_end - new_start;
                    if new_sz != i64::from(*size) {
                        let sz16 = u16::try_from(new_sz).map_err(|_| As2DialectError::Compile {
                            span: None,
                            message: format!("ActionWith body overflow ({new_sz} > 65535)"),
                        })?;
                        byte_patches.push(BytePatch {
                            slot_idx: si,
                            rel_off: new_epc_rel - 2,
                            bytes: sz16.to_le_bytes(),
                        });
                    }
                }
            }
            Action::Try(h) => {
                let try_end = epc.saturating_add(u32::from(h.try_size));
                let catch_end = if h.has_catch {
                    try_end.saturating_add(u32::from(h.catch_size))
                } else {
                    try_end
                };
                let fin_end = if h.has_finally {
                    catch_end.saturating_add(u32::from(h.finally_size))
                } else {
                    catch_end
                };
                if let (
                    Some((si, new_pc_rel, _)),
                    Some((_, _, n_try_s)),
                    Some((_, _, n_try_e)),
                    Some((_, _, n_catch_e)),
                    Some((_, _, n_fin_e)),
                ) = (
                    map_old_voff(voff),
                    map_old_voff(epc),
                    map_old_voff(try_end),
                    map_old_voff(catch_end),
                    map_old_voff(fin_end),
                ) {
                    let n_ts = u16::try_from(n_try_e - n_try_s).map_err(|_| {
                        As2DialectError::Compile {
                            span: None,
                            message: "ActionTry try_size overflow".to_owned(),
                        }
                    })?;
                    let n_cs = u16::try_from(n_catch_e - n_try_e).map_err(|_| {
                        As2DialectError::Compile {
                            span: None,
                            message: "ActionTry catch_size overflow".to_owned(),
                        }
                    })?;
                    let n_fs = u16::try_from(n_fin_e - n_catch_e).map_err(|_| {
                        As2DialectError::Compile {
                            span: None,
                            message: "ActionTry finally_size overflow".to_owned(),
                        }
                    })?;
                    if n_ts != h.try_size {
                        byte_patches.push(BytePatch {
                            slot_idx: si,
                            rel_off: new_pc_rel + 4,
                            bytes: n_ts.to_le_bytes(),
                        });
                    }
                    if n_cs != h.catch_size {
                        byte_patches.push(BytePatch {
                            slot_idx: si,
                            rel_off: new_pc_rel + 6,
                            bytes: n_cs.to_le_bytes(),
                        });
                    }
                    if n_fs != h.finally_size {
                        byte_patches.push(BytePatch {
                            slot_idx: si,
                            rel_off: new_pc_rel + 8,
                            bytes: n_fs.to_le_bytes(),
                        });
                    }
                }
            }
            _ => {}
        }
    }

    for bp in byte_patches {
        let sw = &mut slot_works[bp.slot_idx];
        if bp.rel_off + 2 > sw.body.len() {
            return Err(As2DialectError::Compile {
                span: None,
                message: format!("relocation patch out of bounds in slot {}", sw.slot_id),
            });
        }
        sw.body[bp.rel_off..bp.rel_off + 2].copy_from_slice(&bp.bytes);
        sw.modified = true;
    }

    // 4. Write all modified slots back to `container`.
    {
        let tags = timeline_tags_mut(container, owner)?;
        for sw in slot_works {
            if !sw.modified {
                continue;
            }
            let slot = tags
                .iter_mut()
                .find(|t| t.slot_id == sw.slot_id)
                .ok_or(crate::error::Avm1Error::SwfSlotNotFound(sw.slot_id))?;
            match &mut slot.payload {
                TagPayload::Parsed(typed) => match std::sync::Arc::make_mut(typed) {
                    TypedTag::DoAction(slice) => {
                        *slice = PayloadSlice::from_owned(sw.body);
                    }
                    TypedTag::DoInitAction(init) => {
                        if sw.body.len() >= 2 {
                            init.actions = PayloadSlice::from_owned(sw.body[2..].to_vec());
                        } else {
                            init.actions = PayloadSlice::from_owned(sw.body);
                        }
                    }
                    _ => {
                        return Err(As2DialectError::Compile {
                            span: None,
                            message: format!(
                                "slot {} (code {}) cannot be directly replaced as raw action body",
                                sw.slot_id, slot.code
                            ),
                        });
                    }
                },
                TagPayload::Opaque { owned, .. } => {
                    *owned = Some(std::sync::Arc::from(sw.body));
                }
            }
            slot.dirty = true;
        }
    }
    if !owner.is_stage() {
        container.mark_sprite_dirty(owner);
    }

    Ok(replaced_count)
}
