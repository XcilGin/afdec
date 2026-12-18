//! Structured AVM1 -> `Afdec-AS2` lifter & decompiler (`lift` + `print`).
//!
//! Converts anti-obfuscation [`Avm1Cfg`]s (including cross-tag `Tag 253` clusters and
//! DoSWF-flattened scripts) into clean, 100% re-parseable `Afdec-AS2` ASTs and source text,
//! locally isolating only irreducible or stack-anomalous subgraphs into `raw_actions`.

pub mod expr_lift;
pub mod structurer;

use crate::action::{button_cond, clip_event};
use crate::ast::{
    As2Item, As2Program, EventHandlerDecl, EventSpec, EventTrigger, Stmt,
};
use crate::cfg::{build_standalone_cfg, Avm1Cfg, ClusterEntry, ClusterEntryKind};
use crate::cluster::TimelineCodeCluster;
use crate::printer::print_as2_program_with_codepage;
use afdec_core::SourceSpan;
use afdec_swf::SwfCodepage;
use rustc_hash::FxHashSet;
use std::collections::VecDeque;

/// Result of decompiling an AVM1 script unit to `Afdec-AS2`.
#[derive(Debug, Clone)]
pub struct As2DecompileResult {
    pub program: As2Program,
    pub source: String,
    pub raw_block_count: usize,
    pub swf_version: u8,
}

/// Lifts a specific [`ClusterEntry`] from a [`TimelineCodeCluster`] into an [`As2Program`].
pub fn lift_cluster_entry(cluster: &TimelineCodeCluster, entry: &ClusterEntry) -> As2Program {
    let Some(ref cfg) = cluster.cfg else {
        return As2Program { items: Vec::new() };
    };
    lift_entry_from_cfg(cfg, entry)
}

/// Decompiles a specific [`ClusterEntry`] from a [`TimelineCodeCluster`] into `Afdec-AS2`.
pub fn decompile_cluster_entry(
    cluster: &TimelineCodeCluster,
    entry: &ClusterEntry,
) -> As2DecompileResult {
    decompile_cluster_entry_with_codepage(cluster, entry, SwfCodepage::Utf8)
}

/// Decompiles a specific [`ClusterEntry`] using `codepage` for SWF `<= 5` legacy strings.
pub fn decompile_cluster_entry_with_codepage(
    cluster: &TimelineCodeCluster,
    entry: &ClusterEntry,
    codepage: SwfCodepage,
) -> As2DecompileResult {
    let swf_version = cluster.cfg.as_ref().map(|c| c.swf_version).unwrap_or(8);
    let effective_cp = if swf_version <= 5 {
        codepage
    } else {
        SwfCodepage::Utf8
    };
    let program = lift_cluster_entry(cluster, entry);
    let raw_block_count = count_raw_blocks_in_program(&program);
    let source = print_as2_program_with_codepage(&program, effective_cp);
    As2DecompileResult {
        program,
        source,
        raw_block_count,
        swf_version,
    }
}

/// Computes exact `(bytecode_bytes, instruction_count)` reachable from `entry` inside `cluster`
/// without decompiling or printing ASTs.
pub fn compute_cluster_entry_metrics(
    cluster: &TimelineCodeCluster,
    entry: &ClusterEntry,
) -> (u32, u32) {
    let Some(ref cfg) = cluster.cfg else {
        return (entry.declared_span.len(), 0);
    };
    let mut visited_pcs: FxHashSet<u32> = FxHashSet::default();
    let mut q: VecDeque<u32> = VecDeque::new();
    if cfg.instructions.contains_key(&entry.entry_offset) {
        q.push_back(entry.entry_offset);
    }
    let mut total_bytes: u32 = 0;
    let mut total_instrs: u32 = 0;
    while let Some(pc) = q.pop_front() {
        if !visited_pcs.insert(pc) {
            continue;
        }
        let Some(dec) = cfg.instructions.get(&pc) else {
            continue;
        };
        total_bytes = total_bytes.saturating_add(u32::from(dec.byte_len));
        total_instrs = total_instrs.saturating_add(1);
        let epc = dec.end_offset();
        let nested_end = match &dec.action {
            crate::action::Action::DefineFunction { code_size, .. } => {
                Some(epc.saturating_add(u32::from(*code_size)))
            }
            crate::action::Action::DefineFunction2(h) => {
                Some(epc.saturating_add(u32::from(h.code_size)))
            }
            crate::action::Action::With { size } => Some(epc.saturating_add(u32::from(*size))),
            crate::action::Action::Try(h) => {
                let mut end = epc.saturating_add(u32::from(h.try_size));
                if h.has_catch {
                    end = end.saturating_add(u32::from(h.catch_size));
                }
                if h.has_finally {
                    end = end.saturating_add(u32::from(h.finally_size));
                }
                Some(end)
            }
            _ => None,
        };
        if let Some(nend) = nested_end {
            for (&npc, _) in cfg.instructions.range(epc..nend) {
                if !visited_pcs.contains(&npc) {
                    q.push_back(npc);
                }
            }
        }
        if let Some(succs) = cfg.folded_edges.get(&pc) {
            for &s in succs {
                if !visited_pcs.contains(&s) {
                    q.push_back(s);
                }
            }
        }
    }
    if total_instrs == 0 {
        (entry.declared_span.len(), 0)
    } else {
        (total_bytes, total_instrs)
    }
}

/// Lifts a standalone AVM1 action byte slice into an [`As2Program`].
pub fn lift_actions(actions: &[u8], swf_version: u8) -> As2Program {
    let cfg = build_standalone_cfg(actions, swf_version);
    let stmts = structurer::lift_cfg_entry(&cfg, 0);
    As2Program {
        items: stmts.into_iter().map(As2Item::Stmt).collect(),
    }
}

/// Decompiles a standalone AVM1 action byte slice into `Afdec-AS2`.
pub fn decompile_actions(actions: &[u8], swf_version: u8) -> As2DecompileResult {
    decompile_actions_with_codepage(actions, swf_version, SwfCodepage::Utf8)
}

/// Decompiles a standalone AVM1 action byte slice using `codepage` for SWF `<= 5` legacy strings.
pub fn decompile_actions_with_codepage(
    actions: &[u8],
    swf_version: u8,
    codepage: SwfCodepage,
) -> As2DecompileResult {
    let effective_cp = if swf_version <= 5 {
        codepage
    } else {
        SwfCodepage::Utf8
    };
    let program = lift_actions(actions, swf_version);
    let raw_block_count = count_raw_blocks_in_program(&program);
    let source = print_as2_program_with_codepage(&program, effective_cp);
    As2DecompileResult {
        program,
        source,
        raw_block_count,
        swf_version,
    }
}

/// Lifts a [`ClusterEntry`] from an already-built [`Avm1Cfg`], automatically wrapping
/// `ClipAction` entries in `onClipEvent(...)` and `ButtonAction` entries in `on(...)`.
pub fn lift_entry_from_cfg(cfg: &Avm1Cfg, entry: &ClusterEntry) -> As2Program {
    let body = structurer::lift_cfg_entry(cfg, entry.entry_offset);
    match &entry.kind {
        ClusterEntryKind::ClipAction {
            event_flags,
            key_code,
            ..
        } => {
            let mut specs = Vec::new();
            for &(mask, name) in clip_event::ALL_NAMED {
                if (*event_flags & mask) != 0 {
                    specs.push(EventSpec::Named(name.to_owned()));
                }
            }
            if (*event_flags & clip_event::KEY_PRESS) != 0 {
                specs.push(EventSpec::KeyPress(key_code.unwrap_or(0)));
            }
            if specs.is_empty() {
                specs.push(EventSpec::Named("enterFrame".to_owned()));
            }
            As2Program {
                items: vec![As2Item::EventHandler(EventHandlerDecl {
                    trigger: EventTrigger::ClipEvent(specs),
                    body,
                    span: SourceSpan::default(),
                })],
            }
        }
        ClusterEntryKind::ButtonAction { conditions, .. } => {
            let mut specs = Vec::new();
            for &(mask, name) in button_cond::ALL_NAMED {
                if (*conditions & mask) != 0 {
                    specs.push(EventSpec::Named(name.to_owned()));
                }
            }
            if let Some(kc) = button_cond::key_code(*conditions) {
                specs.push(EventSpec::KeyPress(kc));
            }
            if specs.is_empty() {
                specs.push(EventSpec::Named("release".to_owned()));
            }
            As2Program {
                items: vec![As2Item::EventHandler(EventHandlerDecl {
                    trigger: EventTrigger::ButtonCond(specs),
                    body,
                    span: SourceSpan::default(),
                })],
            }
        }
        ClusterEntryKind::DoAction { .. } | ClusterEntryKind::DoInitAction { .. } => As2Program {
            items: body.into_iter().map(As2Item::Stmt).collect(),
        },
    }
}

fn count_raw_blocks_in_program(prog: &As2Program) -> usize {
    let mut n = 0;
    for item in &prog.items {
        match item {
            As2Item::Stmt(s) => n += count_raw_blocks_in_stmt(s),
            As2Item::EventHandler(ev) => {
                for s in &ev.body {
                    n += count_raw_blocks_in_stmt(s);
                }
            }
            As2Item::Class(cls) => {
                for m in &cls.members {
                    if let crate::ast::ClassMember::Method { decl, .. } = m {
                        for s in &decl.body {
                            n += count_raw_blocks_in_stmt(s);
                        }
                    }
                }
            }
            As2Item::Interface(_) => {}
        }
    }
    n
}

fn count_raw_blocks_in_stmt(stmt: &Stmt) -> usize {
    match stmt {
        Stmt::RawActions(_) => 1,
        Stmt::Block(v) => v.iter().map(count_raw_blocks_in_stmt).sum(),
        Stmt::Function(f) => f.body.iter().map(count_raw_blocks_in_stmt).sum(),
        Stmt::If {
            then_branch,
            else_branch,
            ..
        } => {
            count_raw_blocks_in_stmt(then_branch)
                + else_branch
                    .as_deref()
                    .map(count_raw_blocks_in_stmt)
                    .unwrap_or(0)
        }
        Stmt::While { body, .. }
        | Stmt::DoWhile { body, .. }
        | Stmt::For { body, .. }
        | Stmt::ForIn { body, .. } => count_raw_blocks_in_stmt(body),
        Stmt::Switch { cases, .. } => cases
            .iter()
            .flat_map(|c| &c.body)
            .map(count_raw_blocks_in_stmt)
            .sum(),
        Stmt::Try {
            try_body,
            catch_clause,
            finally_body,
        } => {
            try_body.iter().map(count_raw_blocks_in_stmt).sum::<usize>()
                + catch_clause
                    .as_ref()
                    .map(|c| c.body.iter().map(count_raw_blocks_in_stmt).sum())
                    .unwrap_or(0)
                + finally_body
                    .as_ref()
                    .map(|f| f.iter().map(count_raw_blocks_in_stmt).sum())
                    .unwrap_or(0)
        }
        Stmt::With { body, .. }
        | Stmt::TellTarget { body, .. }
        | Stmt::IfFrameLoaded { body, .. } => body.iter().map(count_raw_blocks_in_stmt).sum(),
        Stmt::Labeled { stmt, .. } => count_raw_blocks_in_stmt(stmt),
        _ => 0,
    }
}
